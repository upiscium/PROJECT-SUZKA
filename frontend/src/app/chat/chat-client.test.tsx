import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { ChatClient } from "./chat-client";

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

function renderWithQuery() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><ChatClient /></QueryClientProvider>);
}

describe("ChatClient", () => {
  it("renders normal chat response without hidden thought fields", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        episode_id: "episode-1",
        response: "Visible answer",
        emotion: { valence: 0.1, arousal: 0.2, optimal_loss: 0.9 },
        model: { model_id: "google/gemma-4-E4B", adapter_id: null },
      }),
    });
    renderWithQuery();

    await userEvent.type(screen.getByPlaceholderText("Send a message to PROJECT-KAGYA (Ctrl+Enter to send)"), "hello");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText("Visible answer")).toBeInTheDocument();
    expect(screen.queryByText(/hidden_thought/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/raw prompt/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/retrieved memory/i)).not.toBeInTheDocument();
  });

  it("shows the user message and a spinner while waiting, and sends with Ctrl+Enter", async () => {
    let resolve: (value: unknown) => void = () => {};
    fetchMock.mockReturnValue(new Promise((r) => { resolve = r; }));
    renderWithQuery();

    await userEvent.type(screen.getByPlaceholderText("Send a message to PROJECT-KAGYA (Ctrl+Enter to send)"), "hi there{Control>}{Enter}{/Control}");

    expect(await screen.findByText("hi there")).toBeInTheDocument();
    expect(screen.getByRole("status", { name: "KAGYA is responding" })).toBeInTheDocument();

    resolve({
      ok: true,
      json: async () => ({
        episode_id: "episode-2",
        response: "Reply",
        emotion: { valence: 0, arousal: 0, optimal_loss: 1 },
        model: { model_id: "google/gemma-4-E4B", adapter_id: null },
      }),
    });
    expect(await screen.findByText("Reply")).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: "KAGYA is responding" })).not.toBeInTheDocument();
  });
});
