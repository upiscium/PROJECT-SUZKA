// R23 (#555): a chat turn the server keeps under the client's own request id.  Sending, waiting and reconnecting are
// separate: the page can be closed or reloaded while the reply is made, and the same id fetches it afterwards.
import { ApiError, api, type ChatRequest, type ChatResponse, type ChatTurnResponse } from "@/lib/api";

// Opt-in at build time (with the server's chat_turns.enabled): off, the page keeps using the synchronous POST /api/chat.
export const durableTurns = (): boolean => process.env.NEXT_PUBLIC_CHAT_TURNS === "1";

export const PENDING_STORAGE_KEY = "suzka.chat.pending";
export type PendingTurn = { request_id: string; message: string; session_id: string | null };

// Mutable on purpose: tests shorten the waits.
export const POLL = { first: 1_000, cap: 3_000, giveUpAfterErrors: 8 };

const FINAL_STATES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);

export class TurnEnded extends Error {
  constructor(
    readonly state: "FAILED" | "CANCELLED",
    readonly reason: string,
  ) {
    super(state === "CANCELLED" ? "The reply was cancelled." : `The reply could not be made (${reason}). Send the message again.`);
  }
}

/** The server does not know the turn any more, or kept the reply but cannot read it back: the wait is over for good. */
export class TurnLost extends Error {}

export function newRequestId(): string {
  const crypto = globalThis.crypto;
  if (crypto?.randomUUID) return crypto.randomUUID();
  return `req-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function readPending(): PendingTurn | null {
  try {
    const raw = window.localStorage.getItem(PENDING_STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<PendingTurn>;
    return typeof value.request_id === "string" && typeof value.message === "string"
      ? { request_id: value.request_id, message: value.message, session_id: typeof value.session_id === "string" ? value.session_id : null }
      : null;
  } catch {
    return null;
  }
}

export function writePending(pending: PendingTurn | null) {
  try {
    if (pending) window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify(pending));
    else window.localStorage.removeItem(PENDING_STORAGE_KEY);
  } catch {
    // Storage may be unavailable (private window); the screen still works, without resuming after a reload.
  }
}

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
  });

/** Poll one turn until it is final.  A dropped connection is retried (that is the point of keeping the turn on the server);
 * a turn the server does not know (404) ends the wait with ``null``. */
export async function waitForTurn(requestId: string, signal?: AbortSignal): Promise<ChatTurnResponse | null> {
  let delay = POLL.first;
  let errors = 0;
  for (;;) {
    if (signal?.aborted) throw new DOMException("aborted", "AbortError");
    try {
      const turn = await api.chatTurn(requestId);
      errors = 0;
      if (FINAL_STATES.has(turn.state)) return turn;
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      if (++errors >= POLL.giveUpAfterErrors) throw error;
    }
    await sleep(delay, signal);
    delay = Math.min(Math.max(delay, 1) * 2, POLL.cap);
  }
}

/** What a COMPLETED turn looks like to the rest of the screen (the same shape the synchronous reply has). */
export function asChatResponse(turn: ChatTurnResponse): ChatResponse {
  const result = turn.result;
  if (!result) throw new TurnLost("The reply was kept but could not be read back. Reload the chat to see it.");
  return {
    episode_id: result.episode_id,
    response: result.response,
    emotion: { valence: result.valence, arousal: result.arousal, optimal_loss: 0 },
    model: { model_id: result.model_id ?? "unknown", adapter_id: result.adapter_id },
    experience_id: result.experience_id,
    command_ticket: turn.command_ticket,
    incarnation: turn.incarnation,
  };
}

/** Send a message as a durable turn and wait for its reply. */
export async function sendTurn(body: ChatRequest, requestId: string, signal?: AbortSignal): Promise<ChatResponse> {
  const first = await api.submitChatTurn({ ...body, request_id: requestId });
  const turn = FINAL_STATES.has(first.state) ? first : await waitForTurn(requestId, signal);
  if (turn === null) throw new TurnLost("The server no longer knows this message. Send it again.");
  if (turn.state !== "COMPLETED") throw new TurnEnded(turn.state as "FAILED" | "CANCELLED", turn.reason);
  return asChatResponse(turn);
}
