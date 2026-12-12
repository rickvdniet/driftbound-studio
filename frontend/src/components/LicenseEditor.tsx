import { useState } from "react";
import { Badge, Btn, Field, api, inputCls } from "./ui";

/** Licence name plus a small "Edit licence" action: records rights evidence on the asset (PATCH
 *  /api/assets/{id}/license), which re-runs the rights evaluation and, after a final QA, the creative QA. */
export function LicenseCell({ a, reload }: { a: any; reload?: () => void }) {
  const lic = a.license ?? {};
  const ev = a.meta?.evaluation;
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({
    commercial_ok: a.commercial_ok ?? lic.commercial_use ?? true, source: lic.source ?? "", tool: lic.tool ?? "",
    evidence_text: lic.evidence?.text ?? "", evidence_url: lic.evidence?.url ?? "",
  });
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const original = !a.license?.name && ["synth", "driftbound", "procedural"].includes(a.provider);
  return (
    <div>
      <span>{lic.name ?? (original ? "original" : "–")}</span>
      {lic.tool && <span className="text-white/40"> · {lic.tool}</span>}
      {a.commercial_ok === false && <> <Badge tone="bad">non-commercial</Badge></>}
      {ev && <> <Badge tone={ev.ok ? "ok" : "bad"}>{ev.ok ? "rights ok" : "rights unclear"}</Badge></>}
      {!original && <button className="ml-2 text-xs text-gold hover:underline" onClick={() => setOpen(!open)}>{open ? "close" : "Edit licence"}</button>}
      {open && (
        <div className="mt-2 grid min-w-[22rem] gap-2 rounded-md border border-white/10 p-2 text-xs">
          <label><input type="checkbox" checked={f.commercial_ok} onChange={(e) => setF({ ...f, commercial_ok: e.target.checked })} /> commercial use allowed</label>
          <Field label="Source"><input className={inputCls} placeholder="user-generated" value={f.source} onChange={(e) => setF({ ...f, source: e.target.value })} /></Field>
          <Field label="Tool"><input className={inputCls} placeholder="ChatGPT" value={f.tool} onChange={(e) => setF({ ...f, tool: e.target.value })} /></Field>
          <Field label="Evidence"><textarea className={inputCls} rows={2} placeholder="Which terms grant the rights" value={f.evidence_text} onChange={(e) => setF({ ...f, evidence_text: e.target.value })} /></Field>
          <Field label="Evidence URL"><input className={inputCls} placeholder="https://…" value={f.evidence_url} onChange={(e) => setF({ ...f, evidence_url: e.target.value })} /></Field>
          <div className="flex items-center gap-2">
            <Btn kind="primary" onClick={async () => {
              const body: any = { commercial_ok: f.commercial_ok };
              for (const k of ["source", "tool", "evidence_text", "evidence_url"] as const) if (f[k].trim()) body[k] = f[k].trim();
              try {
                const r = await api.patch(`/assets/${a.id}/license`, body);
                setMsg({ ok: r.evaluation.ok, text: r.evaluation.ok ? "Saved: usage rights established" : "Saved, still unclear: " + r.evaluation.issues.join("; ") });
                reload?.();
              } catch (x: any) { setMsg({ ok: false, text: String(x.message ?? x) }); }
            }}>Save licence</Btn>
            {msg && <span className={msg.ok ? "text-emerald-300" : "text-amber-200"}>{msg.text}</span>}
          </div>
        </div>)}
    </div>
  );
}
