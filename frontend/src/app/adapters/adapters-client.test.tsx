import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AdaptersClient } from "./adapters-client";

const fetchMock = vi.fn();
const ID = "adapter-0123456789abcdef";
const REVISION = "a".repeat(40);

function adapter(status: string, extra: Record<string, unknown> = {}) {
  return {
    adapter_id: ID, base_model: "m", path: "p", status, dataset_path: "d", dataset_hash: "h", eval_score: null, eval_result_path: null,
    created_at: "t", updated_at: "t", notes: "", provenance_sha256: null, evaluation_sha256: null, approved_by: null, retired_reason: null, ...extra,
  };
}

function serve(status: string, records: unknown[] = []) {
  fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
    const path = String(url).replace("/admin-proxy", "");
    const body = (value: unknown) => ({ ok: true, status: 200, json: async () => value, text: async () => JSON.stringify(value) });
    if (path === "/adapters") return body({ adapters: [adapter(status)] });
    if (path === `/adapters/${ID}/evaluations`) return body({ adapter_id: ID, records, serving_revision: null });
    if (init?.method === "POST") return body(adapter("approved"));
    throw new Error(`unexpected ${path}`);
  });
}

function posts() {
  return fetchMock.mock.calls.filter(([, init]) => init?.method === "POST").map(([url, init]) => [String(url).replace("/admin-proxy/adapters/" + ID, ""), init.body ? JSON.parse(init.body) : {}]);
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><AdaptersClient /></QueryClientProvider>);
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

describe("Adapters page", () => {
  it("accepts a PASS evaluation record by name with the typed revision, and offers no accept for a FAIL record", async () => {
    serve("candidate", [
      { record: `${ID}.eval-aaaaaaaaaaaaaaaa.json`, overall: "PASS", verdicts: { capability: "PASS" }, record_sha256: "x", base_model_revision: REVISION },
      { record: `${ID}.eval-bbbbbbbbbbbbbbbb.json`, overall: "FAIL", verdicts: { capability: "FAIL" }, record_sha256: "y", base_model_revision: REVISION },
    ]);
    renderPage();
    const accept = await screen.findAllByRole("button", { name: "Accept this record" });
    expect(accept).toHaveLength(2);
    expect(accept[1]).toBeDisabled(); // a FAIL record cannot even be offered (the server refuses it as well)
    fireEvent.change(screen.getByPlaceholderText("40-hex revision"), { target: { value: REVISION } });
    fireEvent.click(accept[0]);
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual(["/accept-evaluation", { revision: REVISION, record: `${ID}.eval-aaaaaaaaaaaaaaaa.json` }]);
  });

  it("approves only after the adapter id is typed, and sends the typed text as the confirmation", async () => {
    serve("trial_active");
    renderPage();
    const approve = await screen.findByRole("button", { name: "Approve" });
    expect(approve).toBeDisabled();
    fireEvent.change(screen.getByPlaceholderText(ID), { target: { value: "other" } });
    expect(approve).toBeDisabled();
    fireEvent.change(screen.getByPlaceholderText(ID), { target: { value: ID } });
    expect(approve).toBeEnabled();
    fireEvent.click(approve);
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual(["/approve", { confirm: ID }]);
  });

  it("activates an approved adapter after confirmation, and rolls an active one back only with a reason", async () => {
    serve("approved");
    const first = renderPage();
    fireEvent.change(await screen.findByPlaceholderText(ID), { target: { value: ID } });
    fireEvent.click(screen.getByRole("button", { name: "Activate" }));
    await waitFor(() => expect(posts()).toEqual([["/activate", { confirm: ID }]]));
    first.unmount();

    fetchMock.mockReset();
    serve("active");
    renderPage();
    fireEvent.change(await screen.findByPlaceholderText(ID), { target: { value: ID } });
    const rollback = screen.getByRole("button", { name: "Roll back" });
    expect(rollback).toBeDisabled(); // no reason yet
    fireEvent.change(screen.getByLabelText("Reason for rolling back"), { target: { value: " too chatty " } });
    fireEvent.click(rollback);
    await waitFor(() => expect(posts()).toEqual([["/rollback", { confirm: ID, reason: "too chatty" }]]));
  });

  it("asks before rejecting, and rejects only when the Human agrees", async () => {
    serve("approved");
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    renderPage();
    const reject = await screen.findByRole("button", { name: "Reject" });
    fireEvent.click(reject);
    expect(posts()).toEqual([]);
    fireEvent.click(reject);
    await waitFor(() => expect(posts()).toEqual([["/reject", {}]]));
    expect(confirmSpy).toHaveBeenCalledTimes(2);
  });

  it("shows a refusal with the adapter it belongs to", async () => {
    serve("trial_active");
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url).replace("/admin-proxy", "");
      if (path === "/adapters") return { ok: true, status: 200, json: async () => ({ adapters: [adapter("trial_active")] }), text: async () => "" };
      if (init?.method === "POST") return { ok: false, status: 400, statusText: "Bad Request", text: async () => JSON.stringify({ detail: "EVIDENCE_CHANGED" }) };
      throw new Error(`unexpected ${path}`);
    });
    renderPage();
    fireEvent.change(await screen.findByPlaceholderText(ID), { target: { value: ID } });
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(await screen.findByText(new RegExp(`${ID}: .*EVIDENCE_CHANGED`))).toBeInTheDocument();
  });

  it("trims the typed revision, and a typed confirmation does not survive a move to the next stage", async () => {
    serve("trial_active");
    const first = renderPage();
    fireEvent.change(await screen.findByPlaceholderText("40-hex revision"), { target: { value: `  ${REVISION}  ` } });
    expect((screen.getByPlaceholderText("40-hex revision") as HTMLInputElement).value).toBe(REVISION);
    fireEvent.change(screen.getByPlaceholderText(ID), { target: { value: ID } });
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    await waitFor(() => expect(posts()).toEqual([["/approve", { revision: REVISION, confirm: ID }]]));
    first.unmount();
    fetchMock.mockReset();
    serve("approved");
    renderPage();
    expect(await screen.findByRole("button", { name: "Activate" })).toBeDisabled(); // a fresh row starts with nothing typed
  });

  it("tells the Human that evaluating is done with the CLI and has no evaluate button", async () => {
    serve("candidate");
    renderPage();
    expect(await screen.findByText(/No evaluation record yet/)).toBeInTheDocument();
    expect(screen.getByText(/adapter_cli evaluate/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /evaluate/i })).toBeNull();
  });
});
