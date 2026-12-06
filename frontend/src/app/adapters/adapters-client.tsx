"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, type Adapter, type AdapterActionBody } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { statusTone } from "@/lib/format";

type Move = { adapter: Adapter; action: "accept" | "approve" | "activate" | "rollback" | "reject"; body: AdapterActionBody };

export function AdaptersClient() {
  const queryClient = useQueryClient();
  const [revision, setRevision] = useState("");
  const adapters = useQuery({ queryKey: ["adapters"], queryFn: api.adapters });
  const move = useMutation<Adapter, Error, Move>({
    mutationFn: ({ adapter, action, body }: Move) => runMove(adapter.adapter_id, action, body),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["adapters"] }),
  });

  const grouped = groupByStatus(adapters.data?.adapters ?? []);
  return (
    <div className="page">
      <header>
        <h1 className="page-title">Adapters</h1>
        <p className="page-subtitle">Accept an evaluation record, approve, activate, roll back or reject. The server re-verifies the evidence; evaluating (it uses the GPU) is done with the CLI on the host: <span className="mono">python -m suzka.learning.adapter_cli evaluate ADAPTER --revision REV</span></p>
      </header>
      <label className="field"><span>Serving base model revision (40 hex; leave empty if the server has one)</span><Input value={revision} onChange={(event) => setRevision(event.target.value.trim())} placeholder="40-hex revision" className="mono" /></label>
      {adapters.error ? <p className="error">{adapters.error.message}</p> : null}
      {move.error ? <p className="error">{move.variables ? `${move.variables.adapter.adapter_id}: ` : ""}{move.error.message}</p> : null}
      <div className="grid">
        {Object.entries(grouped).map(([status, items]) => (
          <Card key={status}><CardTitle><Badge data-tone={statusTone(status)}>{status}</Badge></CardTitle>{items.length === 0 ? <p className="muted">No adapters.</p> : items.map((adapter) => <AdapterRow key={adapter.adapter_id} adapter={adapter} revision={revision} busy={move.isPending} onMove={(action, body) => move.mutate({ adapter, action, body: { ...(revision ? { revision } : {}), ...body } })} />)}</Card>
        ))}
      </div>
    </div>
  );
}

function AdapterRow({ adapter, revision, busy, onMove }: { adapter: Adapter; revision: string; busy: boolean; onMove: (action: Move["action"], body: AdapterActionBody) => void }) {
  const [typed, setTyped] = useState("");
  const [reason, setReason] = useState("");
  const confirmed = typed === adapter.adapter_id;
  const records = useQuery({ queryKey: ["adapter-evaluations", adapter.adapter_id], queryFn: () => api.adapterEvaluations(adapter.adapter_id), enabled: adapter.status === "candidate" });
  const needsConfirm = adapter.status === "trial_active" || adapter.status === "approved" || adapter.status === "active";
  return (
    <article className="record">
      <h3>{adapter.adapter_id}</h3>
      <p className="mono">{adapter.path}</p>
      <p className="muted">evaluation {adapter.evaluation_sha256 ? adapter.evaluation_sha256.slice(0, 12) : "none"} / approved by {adapter.approved_by ?? "-"}{adapter.retired_reason ? ` / retired: ${adapter.retired_reason}` : ""}</p>
      {adapter.status === "candidate" ? (
        <div>
          {records.isPending ? <p className="muted">Looking for evaluation records…</p> : null}
          {records.data && records.data.records.length === 0 ? <p className="muted">No evaluation record yet: run the CLI evaluate step on the host.</p> : null}
          {records.data?.records.map((record) => (
            <div key={record.record} className="action-row">
              <span className="mono">{record.record.slice(-26)}</span>
              <Badge data-tone={record.overall === "PASS" ? "success" : "danger"}>{record.overall}</Badge>
              <span className="muted">{Object.entries(record.verdicts).map(([key, value]) => `${key} ${value}`).join(" / ")}</span>
              <Button disabled={busy || record.overall !== "PASS"} onClick={() => onMove("accept", { record: record.record })}>Accept this record</Button>
            </div>
          ))}
        </div>
      ) : null}
      {needsConfirm ? <label className="field"><span>Type the adapter id to confirm</span><Input value={typed} onChange={(event) => setTyped(event.target.value)} placeholder={adapter.adapter_id} className="mono" /></label> : null}
      {adapter.status === "active" ? <label className="field"><span>Reason for rolling back</span><Input value={reason} onChange={(event) => setReason(event.target.value)} /></label> : null}
      <div className="action-row">
        {adapter.status === "trial_active" ? <Button disabled={busy || !confirmed} onClick={() => onMove("approve", { confirm: typed })}>Approve</Button> : null}
        {adapter.status === "approved" ? <Button disabled={busy || !confirmed} onClick={() => onMove("activate", { confirm: typed })}>Activate</Button> : null}
        {adapter.status === "active" ? <Button disabled={busy || !confirmed || reason.trim() === ""} onClick={() => onMove("rollback", { confirm: typed, reason: reason.trim() })}>Roll back</Button> : null}
        {["candidate", "trial_active", "approved"].includes(adapter.status) ? <Button disabled={busy} onClick={() => { if (window.confirm(`Reject ${adapter.adapter_id}? This cannot be undone.`)) onMove("reject", {}); }}>Reject</Button> : null}
      </div>
    </article>
  );
}

function groupByStatus(adapters: Adapter[]): Record<string, Adapter[]> {
  const statuses = ["candidate", "trial_active", "approved", "active", "rejected", "archived"];
  return Object.fromEntries(statuses.map((status) => [status, adapters.filter((adapter) => adapter.status === status)]));
}

function runMove(adapterId: string, action: Move["action"], body: AdapterActionBody) {
  if (action === "accept") return api.acceptEvaluation(adapterId, body);
  if (action === "approve") return api.approveAdapter(adapterId, body);
  if (action === "activate") return api.activateAdapter(adapterId, body);
  if (action === "rollback") return api.rollbackAdapter(adapterId, body);
  return api.rejectAdapter(adapterId);
}
