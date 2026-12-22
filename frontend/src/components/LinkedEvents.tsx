import { useState } from "react";
import { Badge, Btn, Card, Field, api, inputCls } from "./ui";

// Linked events: one schedule per loop shared by picture and sound (scene.events). See backend app/media/events.py.
const DISTANCES: [string, string][] = [["close", "close (thunder after 0.6-2 s)"], ["near", "near (1.5-4 s)"],
  ["distant", "distant (4-9 s)"], ["far", "far away (7-14 s)"]];
const KIND_TEXT: Record<string, string> = {
  lightning: "Lightning: flashes in the window; linked thunder follows each flash.",
  fire: "Fire crackles: loud crackles with a glow bump; glow and fire sound share one flicker.",
  event: "Other event (e.g. log pop): a linked sound and a glow bump at the same moments.",
};

export function kindOf(name: string, spec: any): string {
  return spec?.kind || (name === "lightning" || name === "fire" ? name : "event");
}

export function LinkedEvents({ p, reload }: { p: any; reload: () => void }) {
  const scene = p.data.scene ?? {};
  const events: Record<string, any> = scene.events ?? {};
  const [newName, setNewName] = useState("log_pop");
  const [err, setErr] = useState<string | null>(null);
  const save = async (next: Record<string, any>) => {
    setErr(null);
    const s = { ...scene, events: next };
    if (!Object.keys(next).length) delete s.events;
    try { await api.put(`/projects/${p.id}/config`, { scene: s }); reload(); } catch (e: any) { setErr(String(e.message ?? e)); }
  };
  const nvar = scene.variations ?? 1;
  const loopS = p.data.render.loop_seconds;
  const saveVar = async (n: number) => {
    setErr(null);
    const s = { ...scene, variations: n };
    if (n <= 1) delete s.variations;
    try { await api.put(`/projects/${p.id}/config`, { scene: s }); reload(); } catch (e: any) { setErr(String(e.message ?? e)); }
  };
  const set = (name: string, patch: any) => save({ ...events, [name]: { ...events[name], ...patch } });
  const add = (name: string, spec: any) => { if (!events[name]) save({ ...events, [name]: spec }); };
  const used = (name: string) => {
    const fx = (p.data.animation?.effects ?? []).filter((e: any) => (e.type === "lightning" && (e.params?.link ?? "lightning") === name)
      || (e.type === "glow" && String(e.params?.link ?? "").split(",").map((x: string) => x.trim()).includes(name))).map((e: any) => e.id ?? e.type);
    const snd = (p.data.audio?.layers ?? []).filter((l: any) => l.params?.link === name
      || (l.params?.samples ?? []).some((s: any) => s.link === name)).map((l: any) => l.id);
    return { fx, snd };
  };
  return (
    <Card title="Linked events (sound and picture together)" actions={<>
      <Btn onClick={() => add("lightning", { per_loop: 3, seed: 1, distance: "distant" })} disabled={!!events.lightning}>+ Lightning</Btn>
      <Btn onClick={() => add("fire", { per_loop: 12, seed: 1 })} disabled={!!events.fire}>+ Fire crackles</Btn>
      <input className={`${inputCls} w-24`} value={newName} onChange={(e) => setNewName(e.target.value.replace(/[^a-z0-9_]/gi, "_").toLowerCase())} />
      <Btn onClick={() => add(newName, { per_loop: 2, seed: 1 })} disabled={!newName || !!events[newName]}>+ Other event</Btn></>}>
      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
        <label title="Builds this many loops, each with its own event moments, and plays them one after another. Everything else stays the same, and the joins are seamless. The preview build takes this many times as long.">
          Loop variations <input aria-label="Loop variations" className={`${inputCls} w-14`} type="number" min={1} max={12} step={1} defaultValue={nvar} key={nvar}
            disabled={!Object.keys(events).length}
            onBlur={(e) => { const n = Math.max(1, Math.min(12, Math.round(+e.target.value || 1))); if (n !== nvar) saveVar(n); }} /></label>
        <span className="text-white/60">{nvar > 1
          ? `Events repeat every ${Math.round(nvar * loopS / 6) / 10} min instead of every ${Math.round(loopS / 6) / 10} min. The preview shows all ${nvar} loops and takes ${nvar}× as long to build.`
          : `1 = the same moments every ${Math.round(loopS / 6) / 10} min. More = other moments per loop (longer preview build).`}</span>
      </div>
      <p className="mb-2 text-xs text-white/60">The picture repeats every loop ({p.data.render.loop_seconds} s), so these events happen at the same
        moments in every loop{nvar > 1 ? " of the same variation" : ""}. The linked sounds play at those moments in every loop too, but sound a little different each time.
        To use one: give a lightning or glow effect <code>link</code> = its name, and pick it under "follows" for a thunder or fire layer
        or an occasional sound.</p>
      {!Object.keys(events).length && <p className="text-sm text-white/50">No linked events yet.</p>}
      <div className="space-y-2">{Object.entries(events).map(([name, spec]) => {
        const kind = kindOf(name, spec);
        const u = used(name);
        return (
          <div key={name} className="flex flex-wrap items-end gap-3 rounded border border-white/10 p-2">
            <div className="min-w-[10rem]"><div className="font-medium">{name}</div><div className="text-xs text-white/50">{KIND_TEXT[kind]}</div></div>
            <Field label="Per loop"><input className={`${inputCls} w-16`} type="number" min={0} defaultValue={spec.per_loop ?? (kind === "lightning" ? 3 : kind === "fire" ? 12 : 2)}
              onBlur={(e) => set(name, { per_loop: Math.max(0, Math.round(+e.target.value)) })} /></Field>
            <Field label="Seed"><input className={`${inputCls} w-16`} type="number" defaultValue={spec.seed ?? 1} onBlur={(e) => set(name, { seed: Math.round(+e.target.value) })} /></Field>
            {kind === "lightning" && <Field label="Storm distance"><select className={inputCls} value={spec.distance ?? "distant"}
              onChange={(e) => { const { delay_s, ...rest } = spec; save({ ...events, [name]: { ...rest, distance: e.target.value } }); }}>
              {DISTANCES.map(([v, t]) => <option key={v} value={v}>{t}</option>)}</select></Field>}
            <div className="text-xs text-white/60">
              <div>Picture: {u.fx.length ? u.fx.map((x: string) => <Badge key={x}>{x}</Badge>) : <span className="text-amber-200">nothing linked</span>}</div>
              <div>Sound: {u.snd.length ? u.snd.map((x: string) => <Badge key={x}>{x}</Badge>) : <span className="text-amber-200">nothing linked</span>}</div>
            </div>
            <Btn kind="danger" onClick={() => { const { [name]: _, ...rest } = events; save(rest); }}>Remove</Btn>
          </div>);
      })}</div>
      {err && <p className="mt-2 text-sm text-rose-300">{err}</p>}
    </Card>
  );
}

// "follows" select for thunder / fire layers: which linked event schedule the layer plays with
export function FollowsSelect({ p, layer, onChange }: { p: any; layer: any; onChange: (link: string | null) => void }) {
  const names = Object.keys(p.data.scene?.events ?? {});
  const want = layer.type === "thunder" ? "lightning" : "fire";
  const fit = names.filter((n) => kindOf(n, p.data.scene.events[n]) === want);
  if (!fit.length && !layer.params?.link) return null;
  return (
    <label className="block text-xs">follows <select className={inputCls} value={layer.params?.link ?? ""} onChange={(e) => onChange(e.target.value || null)}>
      <option value="">nothing (random)</option>{[...new Set([...fit, ...(layer.params?.link ? [layer.params.link] : [])])].map((n) => <option key={n}>{n}</option>)}</select></label>
  );
}

// Import a short licensed one-off sound into the "occasional sounds" layer
export function SampleImport({ p, reload, lic }: { p: any; reload: () => void; lic: any }) {
  const [f, setF] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [link, setLink] = useState("");
  const names = Object.keys(p.data.scene?.events ?? {});
  return (
    <div className="mt-3 grid gap-2 border-t border-white/10 pt-3 md:grid-cols-5">
      <Field label="Occasional sound (short one-off: page turn, log pop, creak, owl; under 30 s)"><input type="file" accept="audio/*" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
      <Field label="Name"><input className={inputCls} placeholder="page turn" value={name} onChange={(e) => setName(e.target.value)} /></Field>
      <Field label="Plays"><select className={inputCls} value={link} onChange={(e) => setLink(e.target.value)}>
        <option value="">at random moments</option>{names.map((n) => <option key={n} value={n}>with linked event "{n}"</option>)}</select></Field>
      <div className="self-end text-xs text-white/50">Uses the license, title, creator and source URL filled in above.</div>
      <div className="self-end"><Btn disabled={!f} onClick={async () => {
        const fd = new FormData(); fd.append("file", f!); fd.append("license", JSON.stringify({ ...lic, source: lic.source_url }));
        fd.append("name", name || f!.name.split(".")[0]); if (link) fd.append("link", link);
        const r = await api.post(`/projects/${p.id}/audio/sample-import`, fd);
        if (!r.evaluation.ok) alert("Imported, but publication is blocked until rights are clear: " + r.evaluation.issues.join("; "));
        setF(null); setName(""); reload();
      }}>Add as occasional sound</Btn></div>
    </div>
  );
}
