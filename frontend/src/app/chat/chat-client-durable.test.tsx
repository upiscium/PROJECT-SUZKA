import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatClient } from "./chat-client";
import { PENDING_STORAGE_KEY, POLL } from "./durable-turn";

const fetchMock = vi.fn();
const RESULT = { episode_id: "episode-1", response: "Durable answer", valence: 0.1, arousal: 0.2, experience_id: null, model_id: "gemma", adapter_id: null };

function turn(state: string, extra: Record<string, unknown> = {}) {
  return { request_id: "r", attempt: 1, state, reason: state, cancel_requested: false, created_at: "t", updated_at: "t", result: null, result_unavailable: false, command_ticket: null, incarnation: null, ...extra };
}

type Route = (url: string, init?: RequestInit) => unknown;

const path = (url: unknown) => String(url).replace(/^https?:\/\/[^/]+/, "");

function serve(routes: Record<string, Route>) {
  fetchMock.mockReset();
  fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
    const key = `${init?.method ?? "GET"} ${path(url).split("?")[0]}`;
    const prefix = Object.keys(routes).find((candidate) => key === candidate || (candidate.endsWith("*") && key.startsWith(candidate.slice(0, -1))));
    if (!prefix) throw new Error(`unexpected ${key}`);
    const value = routes[prefix](path(url), init);
    if (value instanceof Error) throw value;
    const body = value as { __status?: number; body?: unknown };
    if (body && body.__status) return { ok: false, status: body.__status, statusText: "x", text: async () => JSON.stringify({ detail: String(body.body ?? "") }) };
    return { ok: true, status: 200, json: async () => value, text: async () => JSON.stringify(value) };
  });
}

function calls(prefix: string) {
  return fetchMock.mock.calls.filter(([url, init]) => `${init?.method ?? "GET"} ${path(url)}`.startsWith(prefix));
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><ChatClient /></QueryClientProvider>);
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_CHAT_TURNS", "1");
  window.localStorage.clear();
  POLL.first = 0;
  POLL.cap = 0;
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllEnvs();
});

const baseRoutes = (extra: Record<string, Route> = {}): Record<string, Route> => ({
  "GET /api/chat/sessions": () => ({ sessions: [] }),
  "POST /api/chat/sessions": () => ({ session_id: "s1", title: "", created_at: "t", updated_at: "t" }),
  ...extra,
});

describe("Chat page with durable turns", () => {
  it("sends through /api/chat/turns with a request id, shows the reply, and forgets the pending record", async () => {
    let polled = 0;
    serve(baseRoutes({
      "POST /api/chat/turns": () => turn("QUEUED"),
      "GET /api/chat/turns/*": () => (++polled < 2 ? turn("RUNNING") : turn("COMPLETED", { result: RESULT })),
    }));
    renderPage();
    fireEvent.change(screen.getByPlaceholderText(/Send a message/), { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    expect(calls("POST /api/chat/turns")).toHaveLength(1);
    expect(calls("POST /api/chat ")).toHaveLength(0); // never the synchronous route
    const body = JSON.parse(calls("POST /api/chat/turns")[0][1].body);
    expect(body).toMatchObject({ message: "hello", chat_session_id: "s1" });
    expect(typeof body.request_id).toBe("string");
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull();
    expect(screen.getAllByText("gemma").length).toBeGreaterThan(0); // the model name comes from the turn's result
  });

  it("a failed turn says so, gives the draft back and clears the pending record", async () => {
    serve(baseRoutes({ "POST /api/chat/turns": () => turn("FAILED", { reason: "INTERRUPTED" }) }));
    renderPage();
    const box = screen.getByPlaceholderText(/Send a message/) as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "try again" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findAllByText(/could not be made \(INTERRUPTED\)/)).not.toHaveLength(0);
    await waitFor(() => expect(box.value).toBe("try again"));
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull();
  });

  it("the Cancel button asks the server to cancel the turn being waited for", async () => {
    let id = "";
    serve(baseRoutes({
      "POST /api/chat/turns": (_url, init) => { id = JSON.parse(String(init?.body)).request_id; return turn("RUNNING"); },
      "GET /api/chat/turns/*": () => turn("RUNNING"),
      "POST /api/chat/turns/*": () => turn("RUNNING", { cancel_requested: true }),
    }));
    POLL.first = 20;
    POLL.cap = 20;
    renderPage();
    fireEvent.change(screen.getByPlaceholderText(/Send a message/), { target: { value: "slow one" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(calls(`POST /api/chat/turns/${id}/cancel`)).toHaveLength(1));
  });

  it("after a reload the pending message is fetched by its id, the chat is reloaded and the composer waits", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r-old", message: "before the reload", session_id: "s1" }));
    let polled = 0;
    serve(baseRoutes({
      "GET /api/chat/turns/*": () => (++polled < 2 ? turn("RUNNING") : turn("COMPLETED", { result: RESULT })),
      "GET /api/chat/sessions/*": () => ({ session: { session_id: "s1", title: "t", created_at: "t", updated_at: "t" }, turns: [
        { role: "user", content: "before the reload", episode_id: null, created_at: "t" },
        { role: "assistant", content: "Durable answer", episode_id: "episode-1", created_at: "t" }] }),
    }));
    renderPage();
    expect(await screen.findByLabelText("Resuming your last message")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    await waitFor(() => expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull());
    expect(calls("POST /api/chat/turns")).toHaveLength(0); // nothing is sent again: the same id is only fetched
    expect(screen.queryByLabelText("Resuming your last message")).toBeNull();
  });

  it("a pending message the server no longer knows is dropped with a note, and the text returns to the composer", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r-gone", message: "lost words", session_id: null }));
    serve(baseRoutes({ "GET /api/chat/turns/*": () => ({ __status: 404, body: "Chat turn not found" }) }));
    renderPage();
    expect(await screen.findByText(/no longer known to the server/)).toBeInTheDocument();
    expect((screen.getByPlaceholderText(/Send a message/) as HTMLTextAreaElement).value).toBe("lost words");
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull();
  });

  it("with durable turns off on the server, the page says so and keeps the chat (a 404 is not 'deleted elsewhere')", async () => {
    serve(baseRoutes({ "POST /api/chat/turns": () => ({ __status: 404, body: "Chat turns are not enabled" }) }));
    renderPage();
    fireEvent.change(screen.getByPlaceholderText(/Send a message/), { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect((await screen.findAllByText(/Durable chat turns are not enabled on the server/)).length).toBeGreaterThan(0);
    expect(screen.queryByText(/deleted elsewhere/)).toBeNull();
    expect(window.localStorage.getItem("suzka.chat.session")).toBe("s1"); // the chat the send opened is kept
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull();
  });

  it("after a dropped connection the same message is sent again with the SAME id, so the server never runs it twice", async () => {
    const ids: string[] = [];
    let attempt = 0;
    serve(baseRoutes({
      "POST /api/chat/turns": (_url, init) => { ids.push(JSON.parse(String(init?.body)).request_id); return ++attempt === 1 ? turn("QUEUED") : turn("COMPLETED", { result: RESULT }); },
      "GET /api/chat/turns/*": () => new TypeError("network down"),
    }));
    POLL.giveUpAfterErrors = 2;
    renderPage();
    const box = screen.getByPlaceholderText(/Send a message/) as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "once only" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(box.value).toBe("once only")); // the draft came back
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).not.toBeNull(); // kept: a reload could still fetch the reply
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    expect(ids).toHaveLength(2);
    expect(ids[1]).toBe(ids[0]);
  });

  it("a new message after a settled failure gets a new id", async () => {
    const ids: string[] = [];
    let attempt = 0;
    serve(baseRoutes({
      "POST /api/chat/turns": (_url, init) => { ids.push(JSON.parse(String(init?.body)).request_id); return ++attempt === 1 ? turn("FAILED", { reason: "INTERRUPTED" }) : turn("COMPLETED", { result: RESULT }); },
    }));
    renderPage();
    const box = screen.getByPlaceholderText(/Send a message/) as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "again" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(box.value).toBe("again"));
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    expect(ids[1]).not.toBe(ids[0]); // FAILED means it never committed: a fresh turn
  });

  it("when the connection is lost while resuming, the record is kept, the composer is released and the Human is told", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r-old", message: "m", session_id: null }));
    serve(baseRoutes({ "GET /api/chat/turns/*": () => new TypeError("network down") }));
    POLL.giveUpAfterErrors = 2;
    renderPage();
    expect(await screen.findByText(/Could not reach the server to fetch the reply/)).toBeInTheDocument();
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).not.toBeNull();
    expect(screen.queryByLabelText("Resuming your last message")).toBeNull();
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
  });

  it("resuming under React StrictMode (effects run twice) still finishes once and releases the composer", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r-old", message: "before", session_id: "s1" }));
    serve(baseRoutes({
      "GET /api/chat/turns/*": () => turn("COMPLETED", { result: RESULT }),
      "GET /api/chat/sessions/*": () => ({ session: { session_id: "s1", title: "t", created_at: "t", updated_at: "t" }, turns: [
        { role: "user", content: "before", episode_id: null, created_at: "t" }, { role: "assistant", content: "Durable answer", episode_id: "episode-1", created_at: "t" }] }),
    }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    render(<React.StrictMode><QueryClientProvider client={client}><ChatClient /></QueryClientProvider></React.StrictMode>);
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByLabelText("Resuming your last message")).toBeNull());
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled(); // empty composer: disabled by emptiness, not stuck
    fireEvent.change(screen.getByPlaceholderText(/Send a message/), { target: { value: "next" } });
    expect(screen.getByRole("button", { name: "Send" })).toBeEnabled();
    expect(window.localStorage.getItem(PENDING_STORAGE_KEY)).toBeNull();
  });

  it("the reply to a resumed turn is shown even when its chat can no longer be opened", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r-old", message: "orphan", session_id: "s-deleted" }));
    serve(baseRoutes({
      "GET /api/chat/turns/*": () => turn("COMPLETED", { result: RESULT }),
      "GET /api/chat/sessions/*": () => ({ __status: 404, body: "Chat session not found" }),
    }));
    renderPage();
    expect(await screen.findByText("Durable answer")).toBeInTheDocument();
    expect(screen.getByText("orphan")).toBeInTheDocument();
  });
});
