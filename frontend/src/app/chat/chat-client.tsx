"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type ChatLogTurn,
  type ChatRequest,
  type ChatResponse,
  type ChatSession,
  type CommandKind,
  type CommandStatus,
} from "@/lib/api";
import {
  TurnEnded,
  TurnLost,
  asChatResponse,
  durableTurns,
  newRequestId,
  readPending,
  sendTurn,
  waitForTurn,
  writePending,
  type PendingTurn,
} from "./durable-turn";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { EmotionMeter } from "@/components/emotion-meter";

type ChatTurn =
  | { role: "user" | "assistant"; content: string; result?: ChatResponse; turnId?: number; failed?: string }
  | { role: "system"; ticketId: string; kind: CommandKind; status: string };

// #370 D1 2-4: poll from 1 s, doubling, for at most 60 s in total.
export const FIRST_POLL_MS = 1_000;
export const POLL_LIMIT_MS = 60_000;

const KIND_LABEL: Record<CommandKind, string> = {
  REVIEW_EXPERIENCE: "Review request",
  COMMIT_REVIEW_EXPERIENCE: "Review commitment",
};

// Settled statuses end polling; "pending" keeps it going.
const FINAL = new Set(["adopted", "accepted", "hold", "unavailable", "dropped", "unknown_after_restart", "not_found"]);

const STATUS_LABEL: Record<string, string> = {
  not_found: "not found (the result is no longer kept)",
  pending: "in progress",
  adopted: "adopted as a Goal",
  accepted: "accepted as a Commitment",
  hold: "on hold",
  unavailable: "unavailable",
  dropped: "dropped",
  unknown_after_restart: "unknown (the server restarted)",
};

// Per-viewer convenience: which session to reopen. Not authoritative state.
export const SESSION_STORAGE_KEY = "suzka.chat.session";

function storedSession(): string | null {
  try {
    return window.localStorage.getItem(SESSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

function storeSession(sessionId: string | null) {
  try {
    if (sessionId) window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    else window.localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Storage may be unavailable (private window); the screen still works.
  }
}

function turnsFromLog(turns: ChatLogTurn[]): ChatTurn[] {
  // Restored turns carry no response metadata, so they offer no review actions.
  return turns.map((turn) => ({ role: turn.role, content: turn.content }));
}

export function reviewCommand(kind: CommandKind, experienceId: string): string {
  // The screen builds the exact command text the owners check (DRV-3).
  return kind === "REVIEW_EXPERIENCE"
    ? `REVIEW_EXPERIENCE:${experienceId}`
    : `COMMIT_REVIEW_EXPERIENCE:1:${experienceId}`;
}

export function ChatClient() {
  const [message, setMessage] = useState("");
  const [history, setHistory] = useState<ChatTurn[]>([]);
  // The composer text that was just sent, so a failed send can put it back.
  const sentDraft = useRef<string | null>(null);
  const nextTurnId = useRef(0);
  const [sessionId, setSessionId] = useState<string | null>(null);
  // The mutation reads the session through a ref so review buttons on an
  // already-rendered turn still post to the current session.
  const sessionRef = useRef<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  // R23 (#555): the id of the turn being waited for (to cancel it), and a turn picked up again after a reload.
  const requestRef = useRef<string | null>(null);
  const [activeRequest, setActiveRequest] = useState<string | null>(null);
  // After a dropped connection the turn may still be running on the server: sending the same message again reuses its id, so
  // it is never run twice (the server returns the turn it already has).
  const lostRef = useRef<{ message: string; sessionId: string | null; requestId: string } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const [resuming, setResuming] = useState<PendingTurn | null>(null);
  const queryClient = useQueryClient();
  const sessions = useQuery({ queryKey: ["chat-sessions"], queryFn: api.chatSessions });

  const selectSession = (id: string | null) => {
    sessionRef.current = id;
    setSessionId(id);
    storeSession(id);
  };

  // Bumped by every load and every send: a load whose token is no longer
  // current (a later click, or a message sent meanwhile) is dropped.
  const loadToken = useRef(0);

  const openSession = async (id: string): Promise<boolean> => {
    const token = ++loadToken.current;
    setLoadError(null);
    try {
      const detail = await api.chatSession(id);
      if (token !== loadToken.current) return false;
      selectSession(id);
      setHistory(turnsFromLog(detail.turns));
      return true;
    } catch (error) {
      if (token !== loadToken.current) return false;
      if (error instanceof ApiError && error.status === 404) {
        if (storedSession() === id) storeSession(null);
        setLoadError("That chat no longer exists.");
      } else {
        setLoadError(error instanceof Error ? error.message : "Could not load the chat.");
      }
      return false;
    }
  };

  useEffect(() => {
    const id = storedSession();
    if (id) void openSession(id);
    // Only on first render: reopen the last session this viewer used.
  }, []);

  const startNewChat = () => {
    loadToken.current += 1;
    selectSession(null);
    setHistory([]);
    setLoadError(null);
  };

  const deleteSession = async (session: ChatSession) => {
    if (!window.confirm(`Delete the chat "${session.title || "Untitled"}"? Only its transcript is removed; SUZKA's memory is not.`)) return;
    try {
      await api.deleteChatSession(session.session_id);
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) {
        setLoadError(error instanceof Error ? error.message : "Could not delete the chat.");
        return;
      }
    }
    if (sessionRef.current === session.session_id) startNewChat();
    void queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
  };

  // R23 (#555): a message sent before a reload or a lost connection: the server still has the turn, fetch its reply.
  useEffect(() => {
    if (!durableTurns()) return;
    const pending = readPending();
    if (!pending) return;
    let cancelled = false;
    const abort = new AbortController();
    setResuming(pending);
    requestRef.current = pending.request_id;
    setActiveRequest(pending.request_id);
    void (async () => {
      try {
        const turn = await waitForTurn(pending.request_id, abort.signal);
        if (cancelled) return;
        if (turn && turn.state === "COMPLETED") {
          const reply = turn.result ? asChatResponse(turn) : null;
          // The transcript was written when the turn completed: reload it, unless the Human has moved to another chat.
          const here = sessionRef.current === null || sessionRef.current === pending.session_id;
          const reloaded = pending.session_id && here ? await openSession(pending.session_id) : false;
          if (cancelled) return;
          if (!reloaded && here && reply) {
            setHistory((current) => [...current, { role: "user", content: pending.message }, { role: "assistant", content: reply.response, result: reply }]);
          } else if (!reply && here) {
            setLoadError("The reply to your last message was kept but could not be read back. Reload the chat to see it.");
          }
          writePending(null);
          void queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
        } else {
          writePending(null);
          setLoadError(turn === null ? "Your last message is no longer known to the server." : turn.state === "CANCELLED" ? "Your last message was cancelled." : "Your last message could not be answered. Send it again.");
          setMessage((draft) => draft || pending.message);
        }
      } catch {
        if (!cancelled) setLoadError("Could not reach the server to fetch the reply to your last message. Reload to try again.");
      } finally {
        if (!cancelled) {
          requestRef.current = null;
          setActiveRequest(null);
          setResuming(null);
        }
      }
    })();
    return () => {
      cancelled = true;
      abort.abort();
    };
    // Only on first render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Leaving the page stops the waiting loop (the server keeps the turn; a reload picks it up again).
  useEffect(() => () => abortRef.current?.abort(), []);

  const cancelTurn = () => {
    // A cancel that comes too late (the reply is already kept) is refused by the server: the reply then simply arrives.
    if (activeRequest) void api.cancelChatTurn(activeRequest).catch(() => undefined);
  };

  const mutation = useMutation({
    mutationFn: async (body: ChatRequest) => {
      let id = sessionRef.current;
      let unsaved = false;
      if (!id) {
        // The first message of a new chat opens its session. The transcript
        // is display-only, so failing to open one never blocks the turn.
        try {
          const created = await api.createChatSession();
          if (typeof created?.session_id === "string") {
            id = created.session_id;
            selectSession(id);
          }
        } catch {
          unsaved = true;
        }
      }
      let result: ChatResponse;
      try {
        const full = id ? { ...body, chat_session_id: id } : body;
        if (durableTurns()) {
          // The server keeps this turn under our own id: closing or reloading the page does not lose the reply.
          const lost = lostRef.current;
          const requestId = lost && lost.message === body.message && lost.sessionId === id ? lost.requestId : newRequestId();
          lostRef.current = null;
          requestRef.current = requestId;
          setActiveRequest(requestId);
          writePending({ request_id: requestId, message: body.message, session_id: id });
          abortRef.current = new AbortController();
          try {
            result = await sendTurn(full, requestId, abortRef.current.signal);
          } catch (error) {
            // Not a refusal and not a settled failure: the connection dropped, the turn may be alive on the server.
            if (!(error instanceof TurnEnded || error instanceof TurnLost || error instanceof ApiError)) {
              lostRef.current = { message: body.message, sessionId: id, requestId };
            }
            throw error;
          }
        } else {
          result = await api.chat(full);
        }
      } catch (error) {
        if (durableTurns() && error instanceof ApiError && error.status === 404 && /not enabled/i.test(error.message)) {
          // Built for durable turns but the server has them off: say so, and keep the chat.
          throw new TurnLost("Durable chat turns are not enabled on the server (chat_turns.enabled is off).");
        }
        // The session was deleted elsewhere: leave it, so the next send opens a new one.
        if (id && error instanceof ApiError && error.status === 404) {
          selectSession(null);
          throw new Error("This chat was deleted elsewhere. Send again to start a new chat.");
        }
        throw error;
      }
      return unsaved ? { ...result, transcript_saved: false } : result;
    },
    // The user's turn shows as soon as it is sent; the reply follows it.
    onMutate: (variables) => {
      loadToken.current += 1;
      const turnId = ++nextTurnId.current;
      setHistory((current) => [...current, { role: "user", content: variables.message, turnId }]);
      return { turnId };
    },
    onError: (error, variables, context) => {
      // A refusal or a settled failure ends the turn; a dropped connection leaves it for a reload to pick up again.
      if (error instanceof TurnEnded || error instanceof TurnLost || error instanceof ApiError) writePending(null);
      // Mark the turn that did not get through, and give the draft back.
      if (context) {
        setHistory((current) =>
          current.map((turn) =>
            "turnId" in turn && turn.turnId === context.turnId ? { ...turn, failed: error.message } : turn,
          ),
        );
      }
      if (sentDraft.current === variables.message) {
        setMessage((draft) => draft || variables.message);
      }
    },
    onSettled: () => {
      sentDraft.current = null;
      requestRef.current = null;
      setActiveRequest(null);
      void queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
    },
    onSuccess: (result) => {
      writePending(null);
      const ticket = result.command_ticket;
      setHistory((current) => [
        ...current,
        { role: "assistant", content: result.response, result },
        ...(ticket
          ? [{ role: "system" as const, ticketId: ticket.ticket_id, kind: ticket.kind, status: ticket.status }]
          : []),
      ]);
    },
  });

  const latest = [...history]
    .reverse()
    .find((turn): turn is Extract<ChatTurn, { result?: ChatResponse }> => "result" in turn && !!turn.result)?.result;
  // The server incarnation of the latest response: a different value means
  // the server restarted, so earlier turns can no longer be reviewed.
  const incarnation = latest?.incarnation ?? null;

  const send = (text: string) => mutation.mutate({ message: text, attachments: [], debug: false });
  const submitDraft = () => {
    if (!message.trim() || mutation.isPending || resuming) return;
    sentDraft.current = message;
    send(message);
    setMessage("");
  };

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="page-title">Chat</h1>
          <p className="page-subtitle">Normal chat shows only user-facing answers and emotion state.</p>
        </div>
        {latest ? <Badge>{latest.model.model_id}</Badge> : null}
      </header>

      <Card className="chat-sessions" aria-label="Chats">
        <div className="chat-sessions-header">
          <CardTitle>Chats</CardTitle>
          <Button type="button" disabled={mutation.isPending} onClick={startNewChat}>New chat</Button>
        </div>
        <ul className="chat-session-list">
          {(sessions.data?.sessions ?? []).map((session) => (
            <li key={session.session_id} className={session.session_id === sessionId ? "active" : undefined}>
              <button
                type="button"
                className="chat-session-open"
                disabled={mutation.isPending}
                aria-current={session.session_id === sessionId ? "true" : undefined}
                onClick={() => void openSession(session.session_id)}
              >
                {session.title || "Untitled"}
              </button>
              <button
                type="button"
                className="chat-session-delete"
                disabled={mutation.isPending}
                aria-label={`Delete ${session.title || "Untitled"}`}
                onClick={() => void deleteSession(session)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
        {loadError ? <p className="error">{loadError}</p> : null}
      </Card>

      {latest ? (
        <Card>
          <CardTitle>Current Model</CardTitle>
          <div className="metadata-row"><span>{latest.model.model_id}</span><span>Adapter: {latest.model.adapter_id ?? "none"}</span></div>
          <EmotionMeter emotion={latest.emotion} />
        </Card>
      ) : null}

      <Card className="chat-history" aria-label="Chat history">
        {history.length === 0 ? <p className="muted">No messages yet.</p> : null}
        {history.map((turn, index) =>
          turn.role === "system" ? (
            <TicketNotice
              key={`system-${turn.ticketId}`}
              ticketId={turn.ticketId}
              kind={turn.kind}
              initialStatus={turn.status}
            />
          ) : (
            <div key={`${turn.role}-${index}`} className={`chat-bubble ${turn.role}`}>
              <strong>{turn.role === "user" ? "You" : "SUZKA"}</strong>
              <p>{turn.content}</p>
              {turn.failed ? <span className="error">Not sent: {turn.failed}</span> : null}
              {turn.role === "assistant" && turn.result?.transcript_saved === false ? (
                <span className="muted">This turn was not saved to the chat history.</span>
              ) : null}
              {turn.role === "assistant" && turn.result ? (
                <ReviewActions
                  result={turn.result}
                  current={incarnation}
                  disabled={mutation.isPending}
                  onSend={send}
                />
              ) : null}
            </div>
          ),
        )}
        {resuming ? (
          <div className="chat-bubble user" role="status" aria-label="Resuming your last message">
            <strong>You</strong>
            <p>{resuming.message}</p>
          </div>
        ) : null}
        {mutation.isPending || resuming ? (
          <div className="chat-bubble assistant pending" role="status" aria-label="SUZKA is responding">
            <strong>SUZKA</strong>
            <span className="spinner" aria-hidden="true" />
            <span className="sr-only">SUZKA is responding…</span>
            {durableTurns() && activeRequest ? <Button type="button" onClick={cancelTurn}>Cancel</Button> : null}
          </div>
        ) : null}
      </Card>

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          submitDraft();
        }}
      >
        <Textarea
          value={message}
          onChange={(event) => setMessage(event.target.value)}
          onKeyDown={(event) => {
            // Ignore Enter while an IME is still composing (e.g. Japanese conversion).
            if (event.nativeEvent.isComposing || event.keyCode === 229) return;
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
              event.preventDefault();
              submitDraft();
            }
          }}
          placeholder="Send a message to PROJECT-SUZKA (Ctrl+Enter to send)"
        />
        <Button disabled={mutation.isPending || !!resuming || !message.trim()} type="submit">{mutation.isPending ? "Sending" : "Send"}</Button>
      </form>

      {mutation.error ? <p className="error">{mutation.error.message}</p> : null}
    </div>
  );
}

function ReviewActions({
  result,
  current,
  disabled,
  onSend,
}: {
  result: ChatResponse;
  current: string | null;
  disabled: boolean;
  onSend: (text: string) => void;
}) {
  const experienceId = result.experience_id;
  // Only turns with an Experience, from a server with an active R16 driver.
  if (!experienceId || !result.incarnation) return null;
  const stale = result.incarnation !== current;
  // A null current incarnation means the driver is now inactive, not that
  // the server restarted (review P2-2).
  const note = current === null ? "Review is unavailable right now." : "Unavailable after a server restart.";
  return (
    <div className="review-actions">
      <Button
        type="button"
        disabled={disabled || stale}
        onClick={() => onSend(reviewCommand("REVIEW_EXPERIENCE", experienceId))}
      >
        Review this
      </Button>
      <Button
        type="button"
        disabled={disabled || stale}
        onClick={() => onSend(reviewCommand("COMMIT_REVIEW_EXPERIENCE", experienceId))}
      >
        Commit to review
      </Button>
      {stale ? <span className="muted">{note}</span> : null}
    </div>
  );
}

function TicketNotice({
  ticketId,
  kind,
  initialStatus,
}: {
  ticketId: string;
  kind: CommandKind;
  initialStatus: string;
}) {
  const [status, setStatus] = useState<CommandStatus>({ status: initialStatus, reason: null });
  const [gaveUp, setGaveUp] = useState(false);

  useEffect(() => {
    // A ticket already settled at submission (e.g. dropped) is not polled.
    if (FINAL.has(initialStatus)) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    // A fixed deadline, so slow requests count toward the 60 s (P2-4).
    const deadline = Date.now() + POLL_LIMIT_MS;
    let delay = FIRST_POLL_MS;
    const poll = () => {
      timer = setTimeout(async () => {
        try {
          const next = await api.commandStatus(ticketId);
          if (cancelled) return;
          setStatus(next);
          if (next.status !== "pending") return;
        } catch (error) {
          if (cancelled) return;
          if (error instanceof ApiError && error.status === 404) {
            // Unknown or evicted: final, not "in progress" (P2-1).
            setStatus({ status: "not_found", reason: null });
            return;
          }
        }
        const remaining = deadline - Date.now();
        if (remaining <= 0) {
          setGaveUp(true);
          return;
        }
        delay = Math.min(delay * 2, remaining);
        poll();
      }, delay);
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [ticketId, initialStatus]);

  const label = STATUS_LABEL[status.status] ?? status.status;
  return (
    <div className="system-notice" role="status" aria-label="System notice">
      <strong>System</strong>
      <p>
        {KIND_LABEL[kind] ?? "Command"}: {label}
        {status.reason ? ` (${status.reason})` : ""}
        {gaveUp && status.status === "pending" ? " — no result yet; resend the request later." : ""}
      </p>
    </div>
  );
}
