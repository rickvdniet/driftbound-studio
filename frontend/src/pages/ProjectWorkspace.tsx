import { useEffect, useRef, useState } from "react";
import { Badge, Btn, Card, Field, JsonEdit, Loading, Progress, api, confirmThen, eur, fmtBytes, inputCls, stateTone } from "../components/ui";
import { LicenseCell } from "../components/LicenseEditor";
import { FollowsSelect, LinkedEvents, SampleImport } from "../components/LinkedEvents";
import { useData } from "../hooks/useData";
import { file } from "../services/api";

function Heartbeat({ job }: { job: any }) {
  // Is the worker alive? Age of its last progress report, ticking every second.
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, []);
  if (job.status !== "running") return <div className="text-xs text-white/50">Waiting for the worker to pick this up…</div>;
  const hb = job.heartbeat_at ?? job.started_at;
  if (!hb) return null;
  const age = Math.max(0, Math.round((now - Date.parse(/[zZ]|[+-]\d\d:\d\d$/.test(hb) ? hb : hb + "Z")) / 1000));
  const tone = age > 300 ? "text-rose-300" : age > 90 ? "text-amber-200" : "text-white/50";
  return <div className={`text-xs ${tone}`}>Worker last reported {age < 60 ? `${age} s` : `${Math.floor(age / 60)} min ${age % 60} s`} ago
    {age > 300 ? " (it may have stopped: check the worker window)" : age > 90 ? " (a long step, like the loop check or QA, can be quiet for a few minutes)" : ""}</div>;
}

const DURATIONS: [string, number][] = [["30 s (test)", 30], ["1 min", 60], ["10 min", 600], ["1 h", 3600], ["2 h", 7200], ["3 h", 10800], ["4 h", 14400], ["8 h", 28800]];
const EFFECT_TYPES = ["light_rays", "particles", "stars", "fog", "glow", "caustics", "shimmer", "sway", "window_droplets", "smoke", "steam", "window_lights", "glass_reflection", "lightning", "window_drops", "living_detail", "surface_reflection"];
const LAYER_TYPES = ["noise", "hum", "ventilation", "wind", "ocean", "drone", "rain", "fire", "rhythm", "thunder", "underwater", "glass_taps"];

export function ProjectWorkspace({ id }: { id: string }) {
  const { data: p, error, reload } = useData<any>(`/projects/${id}`, 3000);
  if (!p) return <Loading error={error} />;
  const assets = (k: string) => p.assets.filter((a: any) => a.kind === k);
  const running = p.jobs.find((j: any) => ["queued", "running"].includes(j.status));
  const d = p.data;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <a href="#projects" className="text-sm text-atmo hover:underline">← Production</a>
        <h1 className="text-2xl font-semibold">{p.name}</h1>
        <Badge tone={stateTone(p.state)}>{p.state}</Badge>
        <Badge>API cost {eur(p.api_cost_eur)}</Badge>
        <Badge>{d.render.duration_hours} h · {d.render.width}×{d.render.height} @ {d.render.fps} fps</Badge>
        <div className="ml-auto flex gap-2">
          {!["PAUSED", "ARCHIVED"].includes(p.state)
            ? <Btn onClick={() => api.post(`/projects/${id}/state`, { state: "PAUSED" }).then(reload)}>Pause</Btn>
            : <Btn onClick={() => api.post(`/projects/${id}/state`, { state: "IMAGE_APPROVED" }).then(reload)}>Resume</Btn>}
          <Btn title="A copy to experiment on: same settings, image, masks, footage and sounds. Previews and preview approvals are not copied. This project is not changed."
            onClick={() => confirmThen("Make a copy of this project to experiment on? This project is not changed.",
              () => api.post(`/projects/${id}/duplicate`).then((r: any) => { location.hash = `projects/${r.id}`; }).catch((e: any) => alert(String(e.message ?? e))))}>Duplicate</Btn>
          <Btn title="Downloads one zip to show this scene's problems to someone else (for example upload it in a Claude chat): settings, check results, the image and three frames at reduced size, masks, depth map and 30 s of the preview sound. No footage, imported sounds, video or keys. Changes nothing."
            onClick={() => { window.location.href = `/api/projects/${id}/diagnostic`; }}>Diagnostic export</Btn>
          <Btn onClick={() => confirmThen("Archive this project? Files are kept.", () => api.post(`/projects/${id}/state`, { state: "ARCHIVED" }).then(reload))}>Archive</Btn>
        </div>
      </div>
      {running && <Card title={`Job #${running.id}: ${running.type}`} actions={<Btn kind="danger" onClick={() => confirmThen(`Cancel job #${running.id} (${running.type})? Progress so far is lost.`, () => api.post(`/jobs/${running.id}/cancel`).then(reload))}>Cancel job</Btn>}>
        <Progress value={running.progress} label={running.message ?? running.status} />
        <Heartbeat job={running} />
        {p.jobs.filter((j: any) => j.status === "queued" && j.id !== running.id).map((j: any) =>
          <div key={j.id} className="text-xs text-white/50">Next: job #{j.id} {j.type} {j.payload?.parts ? `(${j.payload.parts.join(" + ")})` : ""} runs after this one</div>)}</Card>}
      {d.last_error && !running && <Card title={`Last error (job #${d.last_error.job}${d.last_error.at ? `, ${new Date(d.last_error.at).toLocaleString()}` : ""})`}><div className="text-sm text-rose-300">{d.last_error.type}: {d.last_error.error}</div>
        <div className="mt-2"><Btn onClick={() => api.post(`/jobs/${d.last_error.job}/retry`).then(reload)}>Retry that stage</Btn></div></Card>}

      <Guide p={p} />
      <Brief brief={d.brief} />
      <Images p={p} images={assets("image")} reload={reload} />
      {d.approved_image_asset_id && <>
        <Masks p={p} reload={reload} />
        <MakeItReal p={p} reload={reload} />
        <History p={p} reload={reload} />
        <Recipes p={p} reload={reload} />
        <Animation p={p} reload={reload} />
        <LinkedEvents p={p} reload={reload} />
        <Audio p={p} stems={assets("audio_layer")} reload={reload} />
        <PreviewStage p={p} reload={reload} />
      </>}
      {p.preview_approved && <RenderStage p={p} reload={reload} />}
      {d.qa_technical && <Review p={p} thumbs={assets("thumbnail").filter((t: any) => t.role !== "history")} reload={reload} />}
      <Provenance p={p} reload={reload} />
    </div>
  );
}

/** Where this project stands and what to do next, in plain words. Reads the project only. */
function Guide({ p }: { p: any }) {
  const d = p.data, anim = d.animation ?? {};
  const [open, setOpen] = useState(true);
  const order = ["IMAGE_APPROVED", "PREVIEW_READY", "PREVIEW_APPROVED", "RENDERING", "QUALITY_CHECK", "FINAL_REVIEW", "APPROVED", "READY_FOR_UPLOAD", "UPLOADING_PRIVATE", "UPLOADED_PRIVATE", "PUBLISH_APPROVED", "SCHEDULED", "PUBLISHED"];
  const at = (s: string) => order.indexOf(p.state) >= order.indexOf(s) && order.includes(p.state);
  const hasImage = !!d.approved_image_asset_id;
  const maskNames = [...new Set((anim.effects ?? []).filter((e: any) => e.enabled !== false).flatMap((e: any) =>
    [e.mask, e.params?.spill_mask, e.params?.lit_by].filter((m: any) => typeof m === "string" && m !== "glow")))] as string[];
  const noMask = maskNames.filter((m) => !anim.masks?.[m]);
  const hasDepth = p.assets.some((a: any) => a.kind === "depth_map" && a.meta?.image_asset_id === d.approved_image_asset_id);
  const usesDepth = !!(anim.camera?.parallax || (anim.effects ?? []).some((e: any) => e.params?.shape));
  const items: any[] = d.qa_auto?.items ?? [];
  const fails = items.filter((i) => i.status === "fail"), warns = items.filter((i) => i.status === "warn");
  const built = at("PREVIEW_READY") || p.preview_approved;
  const nvar = d.scene?.variations ?? 1;
  const steps: [boolean, string, string][] = [
    [hasImage, "Choose the picture", "Section 1: import or generate, upscale to 4K if it is smaller, then Approve."],
    [hasImage && !noMask.length, "Mark the areas",
      noMask.length ? `Section 2: draw ${noMask.join(", ")}. Effects without their area cover the whole picture or fail to build.`
        : "Section 2: one area per thing that moves or glows (window, flames, candle)."],
    [hasImage && (anim.effects ?? []).length > 0, "Add motion and light", "Section 3: start from a scene recipe, or add effects one by one. Check each with \"Refresh frame\"."],
    [hasDepth || !hasImage ? hasDepth : false, "Optional: depth", hasDepth ? (usesDepth ? "In use by the camera or the firelight." : "Depth map made. Try camera depth 0.5 and room shape 0.4 on the fire glow.")
      : "\"Make depth map\" in section 3 unlocks the camera with depth and firelight that follows the room."],
    [!!d.audio?.layers?.length, "Build the sound", "Sound section: layers, their levels, and a slow ebb on rain or wind so the hours differ."],
    [built, "Build the preview", `Start with the fast preview (half size) to judge the look. Then build the real preview${nvar > 1 ? ` (${nvar} loop variations: ${nvar}× as long)` : ""}.`],
    [built && !fails.length, "Read the checks",
      !items.length ? "After a preview build, the automatic checks appear here."
        : fails.length ? `${fails.length} to fix: ${fails.slice(0, 3).map((i) => i.check).join("; ")}${fails.length > 3 ? "…" : ""}. Each one names the effect and what was measured.`
        : `All passed${warns.length ? `, ${warns.length} to look at: ${warns.slice(0, 2).map((i) => i.check).join("; ")}` : ""}.`],
    [!!p.preview_approved, "Approve the preview", "Watch one whole loop, with sound, on the screen people will use. This is your decision; any later change to effects or sound asks for it again."],
    [at("QUALITY_CHECK"), "Render the full video", "The approved loop is repeated without re-encoding, so this is mostly waiting for the sound."],
    [at("APPROVED"), "Review and approve the final", "Skip through the start, the middle and the end. Check thumbnail, title and description."],
    [at("UPLOADED_PRIVATE"), "Upload as private", "Uploads are always private first. Publishing is a separate approval."],
  ];
  const next = steps.findIndex(([done, title]) => !done && !title.startsWith("Optional"));
  return (
    <Card title={next < 0 ? "Guide: everything is done" : `Guide: next is "${steps[next][1]}"`} actions={<Btn onClick={() => setOpen(!open)}>{open ? "Hide" : "Show steps"}</Btn>}>
      {open && <ol className="space-y-1 text-sm">{steps.map(([done, title, text], i) => (
        <li key={title} className={i === next ? "text-white" : "text-white/50"}>
          <span className="inline-block w-5">{done ? "✓" : i === next ? "→" : "·"}</span><b>{title}.</b> {text}</li>))}</ol>}
    </Card>
  );
}

function Brief({ brief }: { brief: any }) {
  const [open, setOpen] = useState(false);
  return (
    <Card title="Creative brief" actions={<Btn onClick={() => setOpen(!open)}>{open ? "Hide" : "Show"}</Btn>}>
      <div className="text-sm">{brief.environment}</div>
      <div className="mt-1 flex flex-wrap gap-1"><Badge tone="info">{brief.primary_keyword}</Badge>{brief.secondary_keywords.map((k: string) => <Badge key={k}>{k}</Badge>)}</div>
      {open && <div className="mt-3 grid gap-2 text-sm md:grid-cols-2">
        {["creative_direction", "unique_selling_point", "image_prompt", "negative_prompt", "thumbnail_direction", "originality_notes"].map((k) => (
          <div key={k}><div className="text-xs text-atmo">{k.replace(/_/g, " ")}</div><div className="whitespace-pre-wrap">{brief[k]}</div></div>))}
        <div><div className="text-xs text-atmo">audio layers</div>{brief.audio_layers.join(", ")}</div>
        <div><div className="text-xs text-atmo">animated elements</div>{brief.animated_elements.join(", ")}</div>
      </div>}
    </Card>
  );
}

function InpaintForm({ p, a, reload }: { p: any; a: any; reload: () => void }) {
  const masks = Object.keys(p.data.animation?.masks ?? {});
  const [mask, setMask] = useState(masks[0] ?? "");
  const [prompt, setPrompt] = useState("");
  if (!masks.length) return null;
  return (
    <details className="w-full"><summary className="cursor-pointer text-atmo">Fix a detail (inpaint)</summary>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <select aria-label="Inpaint mask" className={inputCls} value={mask} onChange={(e) => setMask(e.target.value)}>{masks.map((m) => <option key={m}>{m}</option>)}</select>
        <input aria-label="Inpaint prompt" className={`${inputCls} flex-1`} placeholder="what should be there, e.g. plain old book pages" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <Btn disabled={!prompt.trim()} title="Redraws only the masked area with the local ComfyUI; makes a new candidate, the original stays"
          onClick={() => api.post(`/projects/${p.id}/images/${a.id}/inpaint`, { mask, prompt }).then(reload)}>Redo area</Btn>
      </div>
      <p className="mt-1 text-[11px] text-white/50">Draw a small mask around the detail in step 2 first. Needs the inpaint workflow in Settings (see docs/SETUP.md).</p>
    </details>
  );
}

function Images({ p, images, reload }: { p: any; images: any[]; reload: () => void }) {
  const [f, setF] = useState<File | null>(null);
  const [lic, setLic] = useState({ name: "user-owned", creator: "", source_url: "", ai_generated: false, realistic: false, commercial_use: true });
  const [prov, setProv] = useState("procedural");
  return (
    <Card title="1 · Visual direction" actions={<>
      <select aria-label="Image provider" className={inputCls} value={prov} onChange={(e) => setProv(e.target.value)}>
        <option value="procedural">Procedural painter (space scenes)</option><option value="comfyui">ComfyUI (local)</option></select>
      <Btn onClick={() => api.post(`/projects/${p.id}/images/generate`, { provider: prov, count: 3 }).then(reload)}>Generate 3 candidates</Btn></>}>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {images.map((a) => (
          <figure key={a.id} className={`overflow-hidden rounded-lg border ${a.role === "approved" ? "border-gold" : "border-white/10"}`}>
            <img src={file(a.path)} alt={`Candidate ${a.id}`} className="aspect-video w-full object-cover" />
            <figcaption className="flex flex-wrap items-center gap-2 p-2 text-xs">
              <Badge tone={a.role === "approved" ? "ok" : "dim"}>{a.role}</Badge><span>{a.provider}{a.seed != null ? ` · seed ${a.seed}` : ""}</span>
              <span>{a.width}×{a.height}</span>
              {a.width && a.width / a.height < 1.7 && <Badge tone="warn">not 16:9: will be cropped, never stretched</Badge>}
              {a.role !== "approved" && <Btn kind="primary" onClick={() => api.post(`/projects/${p.id}/images/${a.id}/approve`).then(reload)}>Approve</Btn>}
              {a.width && a.width < 3840 && <Btn title="Sharper 1440p/4K output. Uses Real-ESRGAN if installed (see Settings), else Lanczos."
                onClick={() => api.post(`/projects/${p.id}/images/${a.id}/upscale`, { target_width: 3840 }).then(reload)}>Upscale to 4K</Btn>}
              <InpaintForm p={p} a={a} reload={reload} />
              {a.meta?.inpainted_from && <Badge tone="dim">inpainted from #{a.meta.inpainted_from}</Badge>}
              {a.meta?.upscale && <Badge tone={a.meta.upscale.method.startsWith("lanczos") ? "warn" : "ok"}>upscaled: {a.meta.upscale.method.split(" ")[0]}</Badge>}
              {a.meta?.upscale?.method?.startsWith("lanczos") && <div className="w-full text-xs text-amber-200">
                ! Fallback upscale (Lanczos + sharpening): Real-ESRGAN was not found, so this is softer than a real 4K upscale. See docs/SETUP.md to install it.</div>}
            </figcaption>
            {a.meta?.quality_note && <div className="px-2 pb-2 text-[11px] text-amber-200/80">{a.meta.quality_note}</div>}
          </figure>))}
      </div>
      <div className="mt-4 grid gap-2 border-t border-white/10 pt-3 md:grid-cols-4">
        <Field label="Import image (own art or from a subscription)"><input type="file" accept="image/*" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
        <Field label="License"><select className={inputCls} value={lic.name} onChange={(e) => setLic({ ...lic, name: e.target.value })}>
          {["user-owned", "CC0-1.0", "CC-BY-4.0", "pixabay-content-license", "custom"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Creator / source URL"><input className={inputCls} value={lic.creator} onChange={(e) => setLic({ ...lic, creator: e.target.value })} placeholder="creator" />
          <input className={inputCls} value={lic.source_url} onChange={(e) => setLic({ ...lic, source_url: e.target.value })} placeholder="https://…" /></Field>
        <div className="flex flex-col gap-1 text-xs">
          <label><input type="checkbox" checked={lic.ai_generated} onChange={(e) => setLic({ ...lic, ai_generated: e.target.checked })} /> AI-generated</label>
          <label><input type="checkbox" checked={lic.realistic} onChange={(e) => setLic({ ...lic, realistic: e.target.checked })} /> Looks realistic</label>
          <Btn disabled={!f} onClick={async () => { const fd = new FormData(); fd.append("file", f!); fd.append("license", JSON.stringify(lic)); await api.post(`/projects/${p.id}/images/import`, fd); reload(); }}>Import</Btn>
        </div>
      </div>
    </Card>
  );
}

function Masks({ p, reload }: { p: any; reload: () => void }) {
  const anim = p.data.animation;
  const masks = anim.masks ?? {};
  const used = [...new Set(anim.effects.map((e: any) => e.mask).filter((m: any) => typeof m === "string"))] as string[];
  const [name, setName] = useState(used.find((u) => !masks[u]) ?? "sky");
  const [pts, setPts] = useState<number[][]>([]);
  const [polys, setPolys] = useState<number[][][]>([]);
  const [bust, setBust] = useState(0);
  const img = p.assets.find((a: any) => a.id === p.data.approved_image_asset_id);
  const ref = useRef<HTMLImageElement>(null);
  const save = async (spec: any) => { await api.put(`/projects/${p.id}/config`, { animation: { ...anim, masks: { ...masks, [name]: spec } } }); setBust(Date.now()); reload(); };
  return (
    <Card title="2 · Region masks">
      <div className="mb-2 flex flex-wrap gap-1 text-xs">
        {used.map((u) => <button key={u} onClick={() => setName(u)}><Badge tone={masks[u] ? "ok" : "warn"}>{u}{masks[u] ? "" : " (undefined → full frame)"}</Badge></button>)}
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <div>
          <div className="relative">
            <img ref={ref} src={file(img?.path)} alt="Click to add polygon points" className="w-full cursor-crosshair rounded"
              onClick={(e) => { const r = (e.target as HTMLImageElement).getBoundingClientRect(); setPts([...pts, [+((e.clientX - r.left) / r.width).toFixed(4), +((e.clientY - r.top) / r.height).toFixed(4)]]); }} />
            <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 1 1" preserveAspectRatio="none">
              {[...polys, pts].map((pl, i) => <polygon key={i} points={pl.map((q) => q.join(",")).join(" ")} fill="rgba(217,201,160,0.25)" stroke="#D9C9A0" strokeWidth={0.003} />)}
            </svg>
          </div>
          <div className="mt-2 flex flex-wrap items-end gap-2">
            <Field label="Mask name"><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} /></Field>
            <Btn disabled={pts.length < 3} onClick={() => { setPolys([...polys, pts]); setPts([]); }}>Close polygon</Btn>
            <Btn onClick={() => { setPts([]); setPolys([]); }}>Clear</Btn>
            <Btn kind="primary" disabled={!polys.length} onClick={() => save({ polygons: polys, feather: 0.006 })}>Save mask "{name}"</Btn>
          </div>
          <p className="mt-1 text-xs text-white/50">Click points on the image, then "Close polygon". Several polygons can form one mask. PNG masks: set {"{"}"png": "projects/{p.id}/masks/x.png"{"}"} in the JSON.</p>
        </div>
        <div>
          {masks[name] && <img alt={`Mask preview ${name}`} className="w-full rounded" src={`/api/projects/${p.id}/mask-preview?name=${encodeURIComponent(name)}&v=${bust}`} />}
          <div className="mt-2"><JsonEdit key={name + bust} rows={6} value={masks[name] ?? { polygons: [], feather: 0.006, invert: false }} onSave={save} /></div>
        </div>
      </div>
    </Card>
  );
}

function Animation({ p, reload }: { p: any; reload: () => void }) {
  const anim = p.data.animation;
  const [t, setT] = useState(0);
  const [bust, setBust] = useState(0);
  const put = async (effects: any[]) => { await api.put(`/projects/${p.id}/config`, { animation: { ...anim, effects } }); reload(); };
  const setFx = (i: number, patch: any) => put(anim.effects.map((e: any, j: number) => (j === i ? { ...e, ...patch } : e)));
  return (
    <Card title="3 · Procedural animation (fixed camera, seamless loop)" actions={<>
      <select aria-label="Add effect" className={inputCls} onChange={(e) => { if (e.target.value) put([...anim.effects, { type: e.target.value, id: `${e.target.value}_${anim.effects.length}`, mask: null, params: {}, seed: anim.effects.length + 1 }]); e.target.value = ""; }}>
        <option value="">+ add effect</option>{EFFECT_TYPES.map((x) => <option key={x}>{x}</option>)}</select>
      <label className="text-xs">output <select aria-label="Output resolution" className={inputCls} value={p.data.render.height}
        onChange={async (e) => { const h = +e.target.value; await api.put(`/projects/${p.id}/config`, { render: { width: Math.round(h * 16 / 9), height: h } }); reload(); }}>
        <option value={1080}>1080p</option><option value={1440}>1440p (recommended)</option><option value={2160}>4K (slow to build)</option></select></label>
      <LoopLength p={p} reload={reload} />
      <label className="text-xs" title="Subtle grain against banding in dark gradients. More grain = bigger files (0.002 ≈ 2x, 0.005 ≈ 8x the size)">grain
        <input aria-label="Film grain" type="range" min={0} max={0.01} step={0.001} defaultValue={anim.grain ?? 0}
          onMouseUp={async (e) => { await api.put(`/projects/${p.id}/config`, { animation: { ...anim, grain: +(e.target as HTMLInputElement).value } }); reload(); }} /> {anim.grain ?? 0}</label></>}>
      <div className="grid gap-3 lg:grid-cols-2">
        <div className="flex flex-col gap-2">
          {anim.effects.map((e: any, i: number) => (
            <div key={i} className="rounded-md border border-white/10 p-2">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <label><input type="checkbox" checked={e.enabled !== false} onChange={(ev) => setFx(i, { enabled: ev.target.checked })} /> <b>{e.id ?? e.type}</b></label>
                <Badge>{e.type}</Badge>
                <select aria-label="Mask" className={inputCls} value={e.mask ?? ""} onChange={(ev) => setFx(i, { mask: ev.target.value || null })}>
                  <option value="">full frame</option>{Object.keys(anim.masks ?? {}).concat(typeof e.mask === "string" && !anim.masks?.[e.mask] ? [e.mask] : []).map((m) => <option key={m}>{m}</option>)}</select>
                <label className="text-xs">intensity <input type="range" min={0} max={2} step={0.05} defaultValue={e.params?.intensity ?? 1}
                  onMouseUp={(ev) => setFx(i, { params: { ...e.params, intensity: +(ev.target as HTMLInputElement).value } })} /></label>
                <label className="text-xs">seed <input className={`${inputCls} w-16`} type="number" defaultValue={e.seed} onBlur={(ev) => setFx(i, { seed: +ev.target.value })} /></label>
                {e.type !== "pan_layer" && anim.effects.some((x: any) => x.type === "pan_layer") &&
                  <label className="text-xs" title="Attached effects are drawn on the pan strip and move with it; their mask is in strip coordinates (0-1 across the strip)">attach to
                    <select aria-label="Attach to pan layer" className={inputCls} value={e.attach_to ?? ""} onChange={(ev) => setFx(i, { attach_to: ev.target.value || undefined })}>
                      <option value="">(frame)</option>{anim.effects.filter((x: any) => x.type === "pan_layer").map((x: any) => <option key={x.id}>{x.id}</option>)}</select></label>}
                {e.id && <Btn title="5 seconds of this effect's area at full output resolution, with every effect on and no sound, from the time of the frame preview. Shows the real size and speed. About a minute; changes nothing."
                  onClick={() => api.post(`/projects/${p.id}/effect-clip`, { effect: e.id, start: t }).then(reload).catch((x: any) => alert(String(x.message ?? x)))}>5 s close-up</Btn>}
                <Btn kind="danger" onClick={() => put(anim.effects.filter((_: any, j: number) => j !== i))}>Remove</Btn>
              </div>
              {e.type === "particles" && (e.params?.streak ?? 0) > 0 && e.params?.kind !== "rain" ? <div className="text-xs text-white/50">
                streak {e.params.streak}: each particle gets a fading tail of {e.params.streak} × its speed per frame</div> : null}
              {e.type === "living_detail" && <div className="flex flex-wrap items-center gap-2 text-xs text-white/60">
                <label>kind <select aria-label="Living detail kind" className={inputCls} value={e.params?.kind ?? "curtain"} onChange={(ev) => setFx(i, { params: { ...e.params, kind: ev.target.value } })}>
                  <option value="curtain">curtain</option><option value="lantern">hanging lantern</option><option value="page_corner">page corner</option><option value="snow_from_branch">snow from a branch</option></select></label>
                <label title="With loop variations: in which part of the other loops it happens. The first loop always has it, so you see it in the preview.">in loops
                  <input aria-label="Living detail share" type="range" min={0} max={1} step={0.1} defaultValue={e.params?.share ?? 0.5}
                    onMouseUp={(ev) => setFx(i, { params: { ...e.params, share: +(ev.target as HTMLInputElement).value } })} /> {Math.round((e.params?.share ?? 0.5) * 100)}%</label>
                <label title="Happens at the strongest gusts of the scene wind (needs scene wind)"><input type="checkbox" checked={e.params?.wind === "gust"}
                  onChange={(ev) => setFx(i, { params: { ...e.params, wind: ev.target.checked ? "gust" : "none" } })} /> with wind gusts</label>
                <span>Moves only now and then and rests in between. Draw a mask around the thing itself; set "pivot" (where it hangs) in parameters. Use "5 s close-up" at its moment to see it.</span></div>}
              {e.type === "glass_reflection" && <div className="text-xs text-white/50">
                static mirror image of the room on the glass, drawn on top of everything (pan layers, snow); blur radius {e.params?.radius ?? 0.025} of the width, opacity {e.params?.opacity ?? 0.1}</div>}
              {e.type === "glow" && e.params?.kind !== "ambient" && !e.attach_to && (() => {
                const dm = p.assets.filter((a: any) => a.kind === "depth_map" && a.meta?.image_asset_id === p.data.approved_image_asset_id).sort((a: any, b: any) => b.id - a.id)[0];
                const path = anim.depth ?? anim.camera?.depth ?? dm?.path;
                if (!path) return <div className="text-xs text-white/50">Light that follows the room's shape: make a depth map first (Camera, below).</div>;
                return <label className="text-xs" title="Surfaces facing the flame get more light, surfaces facing away less. 0.3-0.6 is a good range; check object edges in the frame preview">
                  room shape <input aria-label="Glow room shape" type="range" min={0} max={1} step={0.05} defaultValue={e.params?.shape ?? 0}
                    onPointerUp={async (ev) => { const v = +(ev.target as HTMLInputElement).value; if (v === (e.params?.shape ?? 0)) return;
                      await api.put(`/projects/${p.id}/config`, { animation: { ...anim, depth: path, effects: anim.effects.map((x: any, j: number) => j === i ? { ...x, params: { ...x.params, shape: v } } : x) } }); reload(); setBust(Date.now()); }} /> {e.params?.shape ?? 0}</label>;
              })()}
              {e.type === "video_overlay" && <FootageScan p={p} e={e} set={(params) => setFx(i, { params })} reload={reload} />}
              {e.type === "pan_layer" && <PanLayerControls p={p} e={e} set={(params) => setFx(i, { params })} />}
              <details className="mt-1"><summary className="cursor-pointer text-xs text-atmo">parameters</summary>
                <JsonEdit rows={6} value={e.params ?? {}} onSave={(v) => setFx(i, { params: v })} /></details>
              {p.data?.scene?.daylight?.to === "second_picture" && <div className="text-xs" title="Dawn with a second picture: how strong this effect is in the morning loop. 1 = the same, 0 = off (for example lightning), 0.5 = half. Movement and timing stay the same in both loops.">
                morning × <input aria-label={`${e.id} morning strength`} className={`${inputCls} w-14`} type="number" min={0} max={2} step={0.1} key={`m${e.morning?.intensity ?? 1}`} defaultValue={e.morning?.intensity ?? 1}
                  onBlur={(ev) => { const v = Math.max(0, Math.min(2, +ev.target.value)); if (v === (e.morning?.intensity ?? 1)) return; const { intensity: _, ...rest } = e.morning ?? {}; const m = v === 1 ? rest : { ...rest, intensity: v };
                    const { morning: __, ...bare } = e; put(anim.effects.map((x: any, j: number) => j === i ? (Object.keys(m).length ? { ...bare, morning: m } : bare) : x)); }} />
                {["glow", "light_rays", "lightning", "particles", "fog"].includes(e.type) && <> colour <input aria-label={`${e.id} morning colour`} className={`${inputCls} w-20`} placeholder="#FFC890" key={`c${e.morning?.color ?? ""}`} defaultValue={e.morning?.color ?? ""}
                  onBlur={(ev) => { const v = ev.target.value.trim(); if (v === (e.morning?.color ?? "")) return; if (v && !/^#[0-9a-fA-F]{6}$/.test(v)) { alert("Use a colour like #FFC890"); return; }
                    const { color: _, ...rest } = e.morning ?? {}; const m = v ? { ...rest, color: v } : rest; const { morning: __, ...bare } = e;
                    put(anim.effects.map((x: any, j: number) => j === i ? (Object.keys(m).length ? { ...bare, morning: m } : bare) : x)); }} /></>}</div>}
              {p.data?.scene?.daylight?.to === "second_picture" && e.type === "pan_layer" && <div className="text-xs" title="Dawn with a second picture: another strip for the morning loop, for example the same landscape in grey daylight. Same shape as the night strip, so it moves at the same speed. Best made as an edit of the night strip, so the hills are in the same place while the two fade.">
                morning strip: {e.morning?.path ? <>{String(e.morning.path).split("/").pop()} <button className="underline" onClick={() => { const { path: _, asset_id: __, ...rest } = e.morning; const { morning: ___, ...bare } = e;
                  put(anim.effects.map((x: any, j: number) => j === i ? (Object.keys(rest).length ? { ...bare, morning: rest } : bare) : x)); }}>remove</button></> : "none (the night strip is used)"}
                {" "}licence <select aria-label={`${e.id} morning strip licence`} className={inputCls} defaultValue="user-owned">
                  {["user-owned", "CC0-1.0", "pexels-license", "pixabay-content-license", "custom"].map((x) => <option key={x}>{x}</option>)}</select>
                {" "}<input aria-label={`${e.id} morning strip file`} type="file" accept="image/*" className="text-xs" onChange={async (ev) => {
                  const f = ev.target.files?.[0]; if (!f) return;
                  const name = (ev.target.parentElement?.querySelector("select") as HTMLSelectElement | null)?.value ?? "user-owned";
                  const fd = new FormData(); fd.append("file", f); fd.append("license", JSON.stringify({ name, title: f.name }));
                  try { const r = await api.post(`/projects/${p.id}/pan-layer/${e.id}/morning-strip`, fd); if (r.warnings?.length) alert(r.warnings.join("\n")); reload(); } catch (x: any) { alert(String(x.message ?? x)); } }} />
                <span className="text-white/50"> choose the licence first, then the file.</span></div>}
              {e.type === "particles" && p.data?.scene?.weather && <label className="block text-xs" title="Fewer particles in the loops where the weather is lighter">
                <input type="checkbox" aria-label={`${e.id} follows weather`} checked={(e.params?.weather ?? 0) > 0} onChange={(ev) => { const { weather: _, ...rest } = e.params ?? {}; setFx(i, { params: ev.target.checked ? { ...rest, weather: 1 } : rest }); }} /> follows the weather</label>}
              {e.type === "particles" && e.params?.wind ? <div className="text-xs text-white/50">
                wind {e.params.wind > 0 ? "→ to the right" : "← to the left"}{p.data?.scene?.wind && e.params?.wind_source !== "own"
                  ? `; follows the scene wind (${(p.data.scene.wind.direction?.[0] ?? 1) >= 0 ? "→ right" : "← left"})` : ""}</div> : null}
            </div>))}
          {(p.data?.scene?.variations ?? 1) >= 2 && <div className="mt-2 rounded border border-white/10 p-2 text-xs">
            <label title="Each loop variation gets its own weather: the first loop is as you set it, the others are lighter, down to this share. Rain or snow with 'follows the weather' shows fewer particles in those loops, and sound layers with 'follows weather' get quieter with them. 1 = the same in every loop.">
              Weather between the {p.data.scene.variations} loops: lightest loop <input aria-label="Weather lightest loop" type="range" min={0.2} max={1} step={0.05} key={`w${p.data.scene.weather?.low ?? 1}`} defaultValue={p.data.scene.weather?.low ?? 1}
                onPointerUp={async (ev) => { const v = +(ev.target as HTMLInputElement).value; const { weather: _, ...rest } = p.data.scene;
                  if (v === (p.data.scene.weather?.low ?? 1)) return;
                  try { await api.put(`/projects/${p.id}/config`, { scene: v >= 1 ? rest : { ...rest, weather: { ...(p.data.scene.weather ?? { seed: 1 }), low: v } } }); reload(); } catch (e: any) { alert(String(e.message ?? e)); } }} /> {p.data.scene.weather?.low ?? "off"}</label></div>}
          <Daylight p={p} reload={reload} />
          <LookCamera p={p} reload={reload} refresh={() => setBust(Date.now())} />
          <FootageImport p={p} reload={reload} />
          <PanStripImport p={p} reload={reload} />
          <div className="text-xs text-white/50">Loop length {p.data.render.loop_seconds} s. Changing effects after preview approval invalidates the approval.</div>
        </div>
        <div>
          <FrameCompare p={p} t={t} bust={bust} />
          <div className="mt-2 flex items-center gap-2 text-xs">frame at
            <input aria-label="Preview time" type="range" min={0} max={p.data.render.loop_seconds} step={0.5} value={t} onChange={(e) => setT(+e.target.value)} />{t}s
            <Btn onClick={() => setBust(Date.now())}>Refresh frame</Btn></div>
          {(() => { const c = p.assets.filter((a: any) => a.kind === "effect_clip").at(-1); return c ? <div className="mt-3">
            <div className="mb-1 text-xs text-atmo">Close-up of "{c.meta?.effect}" · {c.width}×{c.height} px of the {c.meta?.of?.[0]}×{c.meta?.of?.[1]} frame, from {c.meta?.start_s}s · {new Date(c.created_at).toLocaleTimeString()}</div>
            <video key={c.id} controls loop muted autoPlay className="max-w-full rounded" src={file(c.path, c.id)} /></div> : null; })()}
        </div>
      </div>
    </Card>
  );
}

/** The frame preview, with an optional before/after slider: the same frame without one effect (or without all). */
function FrameCompare({ p, t, bust }: { p: any; t: number; bust: number }) {
  const ids: string[] = (p.data.animation.effects ?? []).filter((e: any) => e.id && e.enabled !== false).map((e: any) => e.id);
  const [what, setWhat] = useState("");
  const [url, setUrl] = useState("");
  const [pos, setPos] = useState(50);
  const [err, setErr] = useState("");
  useEffect(() => {
    setErr("");
    if (!what) { setUrl(""); return; }
    let live = true;
    const off = what === "*" ? ids : [what];
    fetch(`/api/projects/${p.id}/frame-preview`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ t, format: "jpg", overrides: { effects: Object.fromEntries(off.map((id) => [id, { enabled: false }])) } }) })
      .then((r) => r.ok ? r.blob() : r.json().then((j) => Promise.reject(new Error(j.detail ?? "could not render the comparison"))))
      .then((b) => { if (live) setUrl(URL.createObjectURL(b)); }).catch((e) => { if (live) { setUrl(""); setErr(String(e.message ?? e)); } });
    return () => { live = false; };
  }, [what, t, bust, p.id]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  return (
    <div>
      <div className="relative select-none">
        <img alt="Animated frame preview" className="w-full rounded" src={`/api/projects/${p.id}/frame-preview?t=${t}&v=${bust}`} />
        {url && <>
          <img alt="The same frame without the chosen effect" className="absolute inset-0 h-full w-full rounded" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} src={url} />
          <div className="pointer-events-none absolute inset-y-0 w-px bg-gold" style={{ left: `${pos}%` }} />
          <span className="pointer-events-none absolute left-1 top-1 rounded bg-black/60 px-1 text-[11px]">without</span>
          <span className="pointer-events-none absolute right-1 top-1 rounded bg-black/60 px-1 text-[11px]">with</span></>}
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">compare with
        <select aria-label="Compare without" className={inputCls} value={what} onChange={(e) => setWhat(e.target.value)}>
          <option value="">(off)</option><option value="*">no effects at all</option>{ids.map((i) => <option key={i} value={i}>without {i}</option>)}</select>
        {url && <input aria-label="Before and after divider" type="range" min={0} max={100} value={pos} onChange={(e) => setPos(+e.target.value)} className="grow" />}
        {err && <span className="text-rose-300">{err}</span>}
      </div>
    </div>
  );
}

const LOOK_PRESETS: Record<string, any> = {
  "Cosy evening": { bloom: 0.5, vignette: 0.4, warmth: 0.25, contrast: 0.15 },
  "Cold night": { bloom: 0.3, vignette: 0.45, warmth: -0.35, saturation: -0.15, contrast: 0.15 },
  "Soft day": { bloom: 0.2, vignette: 0.15, warmth: 0.1, saturation: 0.1 },
};

/** Finishing pass (animation.look) and camera move with optional depth (animation.camera). */
/** Scene recipes: reuse a finished scene's effects, look, camera, linked events and generated sound. */
/** Settings history: named snapshots and automatic ones (before changes), with restore. */
/** "Make it real": proposals that fit this scene, from its own settings. The user picks; nothing is automatic. */
function MakeItReal({ p, reload }: { p: any; reload: () => void }) {
  const [list, setList] = useState<any[] | null>(null);
  const [pick, setPick] = useState<Record<string, boolean>>({});
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const sig = JSON.stringify([p.data.animation, p.data.audio, p.data.scene]).length;
  useEffect(() => {
    api.get(`/projects/${p.id}/realism`).then((r: any) => { setList(r.proposals); setPick(Object.fromEntries(r.proposals.map((x: any) => [x.id, x.default]))); }).catch(() => setList([]));
  }, [p.id, sig]);
  if (!list) return null;
  const ids = list.filter((x) => pick[x.id] && !x.needs).map((x) => x.id);
  return (
    <Card title="Make it real: suggestions for this scene">
      {list.length === 0 ? <p className="text-sm text-white/50">Nothing to suggest: the realism settings that fit this scene are in use.</p> : <>
        <p className="mb-2 text-xs text-white/50">Rules of thumb from this scene's effects, sounds and masks, not a measurement. Ticked ones only connect things the scene already has. The others add something new, so they are your choice. Applying changes the settings, so the preview has to be rebuilt and approved again. You can go back under "Undo".</p>
        <div className="space-y-2">{list.map((x) => (
          <label key={x.id} className={`block rounded border border-white/10 p-2 text-sm ${x.needs ? "opacity-60" : ""}`}>
            <input type="checkbox" aria-label={`Suggestion ${x.id}`} className="mr-2" disabled={!!x.needs} checked={!!pick[x.id] && !x.needs} onChange={(e) => setPick({ ...pick, [x.id]: e.target.checked })} />
            <b>{x.title}</b>
            <div className="ml-6 text-xs text-white/60">{x.why}</div>
            {x.needs ? <div className="ml-6 text-xs text-amber-200">First: {x.needs}</div>
              : <div className="ml-6 text-xs text-white/40">{x.changes.join(" · ")}</div>}
          </label>))}</div>
        <div className="mt-2 flex items-center gap-2">
          <Btn disabled={!ids.length || busy} onClick={async () => {
            setBusy(true); setMsg("");
            try { const r = await api.post(`/projects/${p.id}/realism/apply`, { ids }); setMsg(`Applied ${r.applied.length}. Rebuild the preview to see and hear it.`); reload(); }
            catch (e: any) { setMsg(String(e.message ?? e)); }
            setBusy(false); }}>Apply {ids.length} selected</Btn>
          {msg && <span className="text-xs text-amber-200">{msg}</span>}</div></>}
    </Card>
  );
}

function History({ p, reload }: { p: any; reload: () => void }) {
  const [list, setList] = useState<any[]>([]);
  const [name, setName] = useState("");
  const [all, setAll] = useState(false);
  const [msg, setMsg] = useState("");
  const load = () => api.get(`/projects/${p.id}/snapshots`).then(setList).catch(() => {});
  useEffect(() => { load(); }, [p.id, JSON.stringify(p.data.animation).length, JSON.stringify(p.data.audio).length]);
  const fail = (x: any) => setMsg(String(x.message ?? x));
  const shown = all ? list : list.slice(0, 5);
  return (
    <Card title="Undo: earlier settings of this project">
      <div className="flex flex-wrap items-end gap-2 text-xs">
        <Field label="Keep the settings as they are now"><input aria-label="Snapshot name" className={inputCls} value={name} placeholder="e.g. before trying light rays" onChange={(e) => setName(e.target.value)} /></Field>
        <Btn onClick={() => api.post(`/projects/${p.id}/snapshots`, { name: name || "snapshot" }).then((r: any) => { setMsg(r?.unchanged ? "Already saved: nothing changed since the last snapshot." : "Saved."); setName(""); load(); }).catch(fail)}>Save snapshot</Btn>
        <span className="text-white/50">The studio also keeps the settings from before your changes (at most one per 5 minutes). Effects, look, camera, sound, linked events and loop are kept; files are not.</span>
      </div>
      {shown.length > 0 && <table className="mt-2 text-xs"><tbody>{shown.map((s) => (
        <tr key={s.file}><td className="pr-3 text-white/60">{new Date(s.created_at).toLocaleString()}</td>
          <td className="pr-3">{s.name}{s.auto && <span className="text-white/40"> (automatic)</span>}</td>
          <td className="pr-3 text-white/50">{s.effects} effects · {s.layers} sound layers</td>
          <td><Btn onClick={() => confirmThen(`Put back the settings of "${s.name}" (${new Date(s.created_at).toLocaleString()})? The settings of this moment are kept as a snapshot first. An approved preview of other settings will need a rebuild.`,
            () => api.post(`/projects/${p.id}/snapshots/restore`, { file: s.file }).then(() => { setMsg("Restored."); reload(); load(); }).catch(fail))}>Restore</Btn></td></tr>))}</tbody></table>}
      {list.length > 5 && <button className="mt-1 text-xs text-gold hover:underline" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${list.length}`}</button>}
      {msg && <p className="mt-1 text-xs text-amber-200">{msg}</p>}
    </Card>
  );
}

function Recipes({ p, reload }: { p: any; reload: () => void }) {
  const [list, setList] = useState<any[]>([]);
  const [pick, setPick] = useState("");
  const [name, setName] = useState("");
  const [msg, setMsg] = useState("");
  const load = () => api.get("/recipes").then((r: any) => { setList(r); if (!r.some((x: any) => x.name === pick)) setPick(r[0]?.name ?? ""); }).catch(() => {});
  useEffect(() => { load(); }, []);
  const cur = list.find((r) => r.name === pick);
  const fail = (x: any) => setMsg(String(x.message ?? x));
  return (
    <Card title="Scene recipes (reuse a finished scene)">
      <div className="flex flex-wrap items-end gap-2 text-xs">
        <Field label="Start from a recipe"><select aria-label="Recipe" className={inputCls} value={pick} onChange={(e) => setPick(e.target.value)}>
          {!list.length && <option value="">(none saved yet)</option>}{list.map((r) => <option key={r.name}>{r.name}</option>)}</select></Field>
        <Btn disabled={!cur} onClick={() => confirmThen(`Apply "${pick}"? This replaces this project's effects, look, camera, linked events and generated sound layers. Masks, footage, pan layers and imported sounds stay. An approved preview needs a rebuild.`,
          () => api.post(`/projects/${p.id}/apply-recipe`, { name: pick }).then((r: any) => {
            setMsg(r.masks_to_draw?.length ? `Applied. Draw these masks in section 2: ${r.masks_to_draw.join(", ")}.` : "Applied."); reload(); }).catch(fail))}>Apply to this project</Btn>
        {cur && <Btn kind="danger" onClick={() => confirmThen(`Delete the recipe "${pick}"? Projects that used it keep their settings.`, () => api.del(`/recipes/${encodeURIComponent(pick)}`).then(load).catch(fail))}>Delete</Btn>}
        <span className="mx-2 text-white/30">|</span>
        <Field label="Save this project as a recipe"><input aria-label="Recipe name" className={inputCls} value={name} placeholder="e.g. Rainy library" onChange={(e) => setName(e.target.value)} /></Field>
        <Btn disabled={!name.trim()} onClick={() => api.post(`/projects/${p.id}/recipe`, { name }).then((r: any) => {
          setMsg(`Saved "${r.name}".${r.left_out?.length ? ` Not included (they belong to this project's files): ${r.left_out.join(", ")}.` : ""}`); setName(""); load(); }).catch(fail)}>Save</Btn>
      </div>
      {cur && <p className="mt-2 text-xs text-white/60">Effects: {cur.effects.join(", ") || "none"}. Sound: {cur.layers.join(", ") || "none"}.
        {cur.masks_needed.length ? ` Needs masks: ${cur.masks_needed.join(", ")}.` : ""}{cur.from_project ? ` Saved from ${cur.from_project}.` : ""}</p>}
      {msg && <p className="mt-1 text-xs text-amber-200">{msg}</p>}
    </Card>
  );
}

function LookCamera({ p, reload, refresh }: { p: any; reload: () => void; refresh: () => void }) {
  const anim = p.data.animation;
  const look = anim.look ?? {}, cam = anim.camera ?? {};
  const [msg, setMsg] = useState("");
  const save = async (patch: any) => {
    try { await api.put(`/projects/${p.id}/config`, { animation: { ...anim, ...patch } }); setMsg(""); reload(); refresh(); }
    catch (x: any) { setMsg(String(x.message ?? x)); }
  };
  const imgId = p.data.approved_image_asset_id;
  const depths = p.assets.filter((a: any) => a.kind === "depth_map");
  const depth = depths.filter((a: any) => a.meta?.image_asset_id === imgId).sort((a: any, b: any) => b.id - a.id)[0];
  const used = depths.find((a: any) => a.path === cam.depth);
  const slider = (label: string, v: number, min: number, max: number, step: number, set: (v: number) => void, title = "") => (
    <label key={label} title={title}>{label} <input aria-label={label} type="range" min={min} max={max} step={step} defaultValue={v} key={v}
      onPointerUp={(e) => { const n = +(e.target as HTMLInputElement).value; if (n !== v) set(n); }}
      onKeyUp={(e) => { const n = +(e.target as HTMLInputElement).value; if (n !== v) set(n); }} /> {v}</label>);
  const setLook = (k: string) => (v: number) => save({ look: { ...look, [k]: v } });
  return (
    <div className="flex flex-col gap-2 rounded-md border border-white/10 p-2 text-xs">
      <div className="flex flex-wrap items-center gap-2"><b className="text-sm">Look</b>
        {Object.entries(LOOK_PRESETS).map(([n, v]) => <Btn key={n} onClick={() => save({ look: v })}>{n}</Btn>)}
        {anim.look && <Btn onClick={() => save({ look: null })}>Off</Btn>}</div>
      <div className="flex flex-wrap gap-3">
        {slider("glow", look.bloom ?? 0, 0, 1, 0.05, setLook("bloom"), "Soft light around bright parts (fire, candles, lamps, windows)")}
        {slider("vignette", look.vignette ?? 0, 0, 1, 0.05, setLook("vignette"), "Darker corners")}
        {slider("warmth", look.warmth ?? 0, -1, 1, 0.05, setLook("warmth"))}
        {slider("saturation", look.saturation ?? 0, -1, 1, 0.05, setLook("saturation"))}
        {slider("contrast", look.contrast ?? 0, 0, 1, 0.05, setLook("contrast"), "Deepens the dark parts too: use little in night scenes")}</div>
      <div className="flex flex-wrap items-center gap-3"><b className="text-sm">Camera</b>
        {slider("zoom", cam.zoom ?? 0, 0, 0.02, 0.001, (v) => save({ camera: { ...cam, zoom: v } }), "Slow push-in and back, once per loop (max 2%)")}
        {slider("drift", cam.drift ?? 0, 0, 1, 0.05, (v) => save({ camera: { ...cam, drift: v } }), "Sideways movement inside the zoom margin")}
        {(depth || cam.depth) && slider("depth", cam.parallax ?? 0, 0, 1, 0.05,
          (v) => save({ camera: { ...cam, zoom: cam.zoom || 0.015, parallax: v, depth: depth?.path ?? cam.depth } }),
          "Near things move more than far things. Above ~0.7, check straight edges in a fast preview")}
        {!depth && imgId && <Btn title="Estimates near and far in the approved image, on your own computer. Changes no settings."
          onClick={() => api.post(`/projects/${p.id}/images/${imgId}/depth`).then(() => { setMsg(""); reload(); }).catch((x: any) => setMsg(String(x.message ?? x)))}>Make depth map</Btn>}
        {used && used.meta?.image_asset_id !== imgId && <span className="text-amber-200">This depth map belongs to another image. {depth ? "Move the depth slider to switch to the new one." : "Make a new one."}</span>}</div>
      {msg && <div className="text-amber-200">{msg}</div>}
    </div>
  );
}

function LoopLength({ p, reload }: { p: any; reload: () => void }) {
  const r = p.data.render;
  const [msg, setMsg] = useState("");
  return (
    <label className="text-xs" title="Length of the seamless visual loop. Every effect repeats exactly once per loop; the preview shows one full loop and the final repeats it. Longer loops hide repetition better but take proportionally longer to build. Changing it invalidates an approved preview.">
      loop <input aria-label="Loop length in seconds" className={`${inputCls} w-16`} type="number" min={2} max={600} step={1} defaultValue={r.loop_seconds}
        key={r.loop_seconds}
        onBlur={async (e) => {
          const v = +e.target.value;
          if (v === r.loop_seconds) return;
          try { await api.put(`/projects/${p.id}/config`, { render: { loop_seconds: v } }); setMsg(""); reload(); }
          catch (x: any) { setMsg(String(x.message ?? x)); e.target.value = String(r.loop_seconds); }
        }} /> s{msg && <span className="ml-1 text-amber-200">{msg}</span>}</label>
  );
}

/** Speed of a pan layer is derived: one loop moves tiles_per_loop x the rendered strip width. */
function panSpeed1920(params: any, render: { width: number; height: number; loop_seconds: number }) {
  const aspect = +params.strip_aspect;
  if (!aspect) return null;
  const stripW1920 = aspect * (+(params.scale ?? 0.5)) * 1920 * render.height / render.width;
  return (params.direction === 1 ? 1 : -1) * (+(params.tiles_per_loop ?? 1)) * stripW1920 / render.loop_seconds;
}

function PanLayerControls({ p, e, set }: { p: any; e: any; set: (params: any) => void }) {
  const pr = e.params ?? {};
  const tiles = pr.tiles_per_loop ?? 1;
  const okTiles = Number.isInteger(+tiles) && +tiles >= 1;
  const okDir = pr.direction === 1 || pr.direction === -1 || pr.direction === undefined;
  const v = panSpeed1920(pr, p.data.render);
  const kids = p.data.animation.effects.filter((x: any) => x.attach_to === e.id).map((x: any) => x.id ?? x.type);
  const sameZ = p.data.animation.effects.filter((x: any) => x !== e && x.type === "pan_layer" && x.enabled !== false && e.enabled !== false
    && x.mask === e.mask && +(x.params?.z ?? 0) === +(pr.z ?? 0)).map((x: any) => x.id);
  return (
    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
      <label>tiles per loop <input aria-label="Tiles per loop" className={`${inputCls} w-14`} type="number" min={1} step={1} defaultValue={tiles}
        onBlur={(ev) => set({ ...pr, tiles_per_loop: Math.max(1, Math.round(+ev.target.value)) })} /></label>
      <label>direction <select aria-label="Pan direction" className={inputCls} value={pr.direction ?? -1} onChange={(ev) => set({ ...pr, direction: +ev.target.value })}>
        <option value={-1}>← moves left</option><option value={1}>→ moves right</option></select></label>
      <span className={okTiles && okDir ? "text-white/60" : "text-amber-200"}>
        {v === null ? "speed: unknown (strip aspect missing; re-import the strip)" : `${Math.abs(v).toFixed(1)} px/s @1920 ${v >= 0 ? "→" : "←"}`}
        {` · one loop = ${tiles} × strip width`}</span>
      {!okTiles && <span className="text-amber-200">tiles per loop must be a whole number ≥ 1, or the loop jumps</span>}
      {!okDir && <span className="text-amber-200">direction must be +1 or −1</span>}
      <label title="Drawing order among pan layers: lower z is drawn first (further away)">z <input aria-label="Pan layer z" className={`${inputCls} w-14`} type="number" step={1} defaultValue={pr.z ?? 0}
        onBlur={(ev) => set({ ...pr, z: +ev.target.value })} /></label>
      {sameZ.length > 0 && <span className="text-amber-200">same z as {sameZ.join(", ")} on mask "{e.mask}": list order decides; give the far layer the lower z</span>}
      {kids.length > 0 && <span className="text-white/50">carries: {kids.join(", ")}</span>}
    </div>
  );
}

function PanStripImport({ p, reload }: { p: any; reload: () => void }) {
  const masks = Object.keys(p.data.animation.masks ?? {});
  const [f, setF] = useState<File | null>(null);
  const [mask, setMask] = useState(masks.includes("window") ? "window" : masks[0] ?? "");
  const [id, setId] = useState("valley");
  const [lic, setLic] = useState({ name: "user-owned", creator: "", source_url: "" });
  const [msg, setMsg] = useState<string[]>([]);
  return (
    <details className="rounded-md border border-gold/30 p-2">
      <summary className="cursor-pointer text-sm text-gold">+ Pan layer (parallax landscape behind a window)</summary>
      <p className="mt-1 text-xs text-white/60">An RGBA PNG strip whose right edge continues into its left edge. It slides behind the mask and
        travels exactly a whole number of strip widths per loop, so the loop is seamless. Set height and position with scale and y_offset (fractions of the frame height) in the parameters.</p>
      <div className="mt-2 grid gap-2 md:grid-cols-2">
        <Field label="Strip (RGBA PNG)"><input type="file" accept="image/png" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
        <Field label="Show inside mask"><select className={inputCls} value={mask} onChange={(e) => setMask(e.target.value)}>
          {masks.map((m) => <option key={m}>{m}</option>)}</select></Field>
        <Field label="Layer id"><input className={inputCls} value={id} onChange={(e) => setId(e.target.value)} /></Field>
        <Field label="License"><select className={inputCls} value={lic.name} onChange={(e) => setLic({ ...lic, name: e.target.value })}>
          {["user-owned", "CC0-1.0", "pexels-license", "pixabay-content-license", "custom"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Creator"><input className={inputCls} value={lic.creator} onChange={(e) => setLic({ ...lic, creator: e.target.value })} /></Field>
        <Field label="Source URL"><input className={inputCls} value={lic.source_url} onChange={(e) => setLic({ ...lic, source_url: e.target.value })} /></Field>
        <div className="self-end"><Btn kind="primary" disabled={!f || !mask} onClick={async () => {
          const fd = new FormData(); fd.append("file", f!); fd.append("mask", mask); fd.append("layer_id", id);
          fd.append("license", JSON.stringify({ ...lic, title: f!.name, source: lic.source_url }));
          const r = await api.post(`/projects/${p.id}/pan-layer/import`, fd);
          const notes = [...r.warnings];
          if (!r.evaluation.ok) notes.push("Publication is blocked until rights are clear: " + r.evaluation.issues.join("; "));
          setMsg(notes);
          reload();
        }}>Import & add pan layer</Btn></div>
      </div>
      {msg.map((m) => <p key={m} className="mt-1 text-xs text-amber-200">{m}</p>)}
      {!masks.length && <p className="mt-1 text-xs text-amber-200">Draw a mask first (e.g. "window" over the glass).</p>}
    </details>
  );
}

function FootageScan({ p, e, set, reload }: { p: any; e: any; set: (params: any) => void; reload: () => void }) {
  const clip = p.assets.find((a: any) => a.id === e.params?.asset_id);
  if (!clip) return null;
  const sc = clip.meta?.scan;
  const trim = e.params?.trim;
  const inTrim = (sc?.glitches ?? []).filter((g: any) => !trim || (g.end_s > trim[0] && g.start_s < trim[1]));
  return (
    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
      {!sc ? <span className="text-white/50">not scanned for flashes yet</span>
        : inTrim.length ? <><Badge tone="warn">{inTrim.length} flash/glitch{inTrim.length > 1 ? "es" : ""}</Badge>
          <span className="text-amber-200">{inTrim.map((g: any) => `${g.kind} at ${g.start_s.toFixed(2)} s${g.ratio ? ` (${g.ratio}x)` : ""}`).join(", ")}</span>
          {sc.clean_trim && <Btn title="Use only the longest stretch without flashes (sets trim)"
            onClick={() => set({ ...e.params, trim: sc.clean_trim })}>Use clean part {sc.clean_trim[0]}–{sc.clean_trim[1]} s</Btn>}</>
        : <Badge tone="ok">no flashes{trim ? " in the used part" : ""}</Badge>}
      {trim && <span className="text-white/50">trim {trim[0]}–{trim[1]} s</span>}
      <Btn onClick={() => api.post(`/projects/${p.id}/video/${clip.id}/scan`).then(reload)}>Scan for flashes</Btn>
    </div>
  );
}

function FootageImport({ p, reload }: { p: any; reload: () => void }) {
  const masks = Object.keys(p.data.animation.masks ?? {});
  const [f, setF] = useState<File | null>(null);
  const [mask, setMask] = useState(masks.includes("flames") ? "flames" : masks[0] ?? "");
  const [lic, setLic] = useState({ name: "pexels-license", creator: "", source_url: "", title: "" });
  return (
    <details className="rounded-md border border-gold/30 p-2">
      <summary className="cursor-pointer text-sm text-gold">+ Real footage overlay (e.g. a fire clip)</summary>
      <p className="mt-1 text-xs text-white/60">A short real clip (5–30 s, ideally flames on a dark background) is blended into a mask, looped seamlessly. Free sources with commercial use: Pexels, Pixabay. Always record creator and URL.</p>
      <div className="mt-2 grid gap-2 md:grid-cols-2">
        <Field label="Video clip"><input type="file" accept="video/*,.mp4,.mov,.webm" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
        <Field label="Blend into mask"><select className={inputCls} value={mask} onChange={(e) => setMask(e.target.value)}>
          {masks.map((m) => <option key={m}>{m}</option>)}</select></Field>
        <Field label="License"><select className={inputCls} value={lic.name} onChange={(e) => setLic({ ...lic, name: e.target.value })}>
          {["pexels-license", "pixabay-content-license", "CC0-1.0", "user-owned", "custom"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Creator"><input className={inputCls} value={lic.creator} onChange={(e) => setLic({ ...lic, creator: e.target.value })} /></Field>
        <Field label="Source URL"><input className={inputCls} value={lic.source_url} onChange={(e) => setLic({ ...lic, source_url: e.target.value })} /></Field>
        <div className="self-end"><Btn kind="primary" disabled={!f || !mask} onClick={async () => {
          const fd = new FormData(); fd.append("file", f!); fd.append("mask", mask); fd.append("license", JSON.stringify({ ...lic, title: f!.name, source: lic.source_url }));
          const r = await api.post(`/projects/${p.id}/video/import`, fd);
          if (!r.evaluation.ok) alert("Imported, but publication is blocked until rights are clear: " + r.evaluation.issues.join("; "));
          if (r.scan?.glitches?.length) alert(`This clip has ${r.scan.glitches.length} flash/glitch(es): ` + r.scan.glitches.map((g: any) => `${g.kind} at ${g.start_s} s`).join(", ")
            + `. Use "Use clean part" on the overlay to trim around them.`);
          reload();
        }}>Import & add overlay</Btn></div>
      </div>
      {!masks.length && <p className="mt-1 text-xs text-amber-200">Draw a mask first (e.g. "flames" around the fire).</p>}
    </details>
  );
}

function Audio({ p, stems, reload }: { p: any; stems: any[]; reload: () => void }) {
  const audio = p.data.audio;
  const [mute, setMute] = useState<Record<string, boolean>>({});
  const [solo, setSolo] = useState<string | null>(null);
  const players = useRef<Record<string, HTMLAudioElement | null>>({});
  const [f, setF] = useState<File | null>(null);
  const [lic, setLic] = useState({ name: "CC0-1.0", creator: "", source_url: "", title: "" });
  const put = async (layers: any[], extra: any = {}) => { await api.put(`/projects/${p.id}/config`, { audio: { ...audio, layers, ...extra } }); reload(); };
  const setL = (i: number, patch: any) => put(audio.layers.map((l: any, j: number) => (j === i ? { ...l, ...patch } : l)));
  useEffect(() => { Object.entries(players.current).forEach(([id, el]) => { if (el) el.muted = !!mute[id] || (solo !== null && solo !== id); }); }, [mute, solo]);
  const all = (fn: (a: HTMLAudioElement) => void) => Object.values(players.current).forEach((a) => a && fn(a));
  return (
    <Card title="4 · Soundscape (procedural synthesis + licensed recordings)" actions={<>
      <select aria-label="Add layer" className={inputCls} onChange={(e) => { if (e.target.value) put([...audio.layers, { id: `${e.target.value}_${audio.layers.length}`, type: e.target.value, gain_db: -18, seed: audio.layers.length + 11, params: e.target.value === "glass_taps" ? { per_minute: 40, softness: 0.6, character: "rain" } : {}, ...(e.target.value === "thunder" ? { highpass_hz: 40 } : {}) }]); e.target.value = ""; }}>
        <option value="">+ add layer</option>{LAYER_TYPES.map((x) => <option key={x}>{x}</option>)}</select>
      <label className="text-xs">profile <select className={inputCls} value={audio.profile} onChange={(e) => put(audio.layers, { profile: e.target.value })}><option>sleep</option><option>focus</option></select></label>
      <Btn title="Set each layer's pan so it averages to the middle, measured on the stems of the last preview build"
        onClick={async () => { const r = await api.post(`/projects/${p.id}/audio/auto-centre`);
          alert(r.changes.length ? r.changes.map((c: any) => `${c.layer}: ${c.measured_db > 0 ? "leaned left" : "leaned right"} ${Math.abs(c.measured_db).toFixed(1)} dB, pan ${c.pan_before} → ${c.pan_after}`).join("\n") : "All layers are already centred.");
          reload(); }}>Auto centre</Btn>
      <label className="text-xs" title="A soft reverb, so the sounds are heard inside a room. 0 = off. 0.15-0.3 is natural; more sounds like a cave.">room
        <input aria-label="Room amount" type="range" min={0} max={0.6} step={0.05} defaultValue={audio.room?.amount ?? 0} key={`ra${audio.room?.amount ?? 0}`}
          onPointerUp={(e) => { const v = +(e.target as HTMLInputElement).value; if (v !== (audio.room?.amount ?? 0)) put(audio.layers, { room: { ...(audio.room ?? { size: 0.4 }), amount: v } }); }} /> {audio.room?.amount ?? 0}</label>
      <label className="text-xs" title="0 = small study with books and wood, 1 = large stone hall">size
        <input aria-label="Room size" type="range" min={0} max={1} step={0.1} defaultValue={audio.room?.size ?? 0.4} key={`rs${audio.room?.size ?? 0.4}`} disabled={!audio.room?.amount}
          onPointerUp={(e) => { const v = +(e.target as HTMLInputElement).value; if (v !== (audio.room?.size ?? 0.4)) put(audio.layers, { room: { ...audio.room, size: v } }); }} /></label>
      <label className="text-xs">mix seed <input className={`${inputCls} w-16`} type="number" defaultValue={audio.seed} onBlur={(e) => put(audio.layers, { seed: +e.target.value })} /></label></>}>
      <div className="overflow-x-auto"><table>
        <thead><tr><th>Layer</th><th>Type</th><th>Gain dB</th><th>Pan</th><th>Variation dB</th><th title="The layer slowly gets quieter by up to this much and comes back, once per period. It is at full strength at the start, so the preview is the loudest moment. Example: rain 8 dB over 40 min.">Slow ebb dB / min</th><th title="The night moves on: over the whole video this layer goes down by this many dB, once, and stays there (thunder -30 = the storm passes, rain -6 = it thins out, fire -5 = it settles). It starts after the first 30% of the video and never in the first 15 minutes, so the preview is not affected.">Later in the night dB</th><th title="Heard through the window: the highs are held back. 0 = in the room, 0.7 = rain or thunder outside.">Outside</th><th>HP / LP Hz</th><th>Seed</th><th>Render</th><th>Preview stem</th><th /></tr></thead>
        <tbody>{audio.layers.map((l: any, i: number) => {
          const stem = stems.find((s) => s.meta?.layer_id === l.id);
          return (
            <tr key={l.id}>
              <td>{l.id}</td><td><Badge>{l.type === "sparse" ? "occasional sounds" : l.type}</Badge>
                {(l.type === "thunder" || l.type === "fire") && <FollowsSelect p={p} layer={l} onChange={(link) => {
                  const { link: _, ...rest } = l.params ?? {}; setL(i, { params: link ? { ...rest, link } : rest }); }} />}
                {p.data?.scene?.weather && l.type !== "sparse" && l.type !== "thunder" && <label className="block text-xs" title="Gets quieter in the loops where the weather is lighter, together with the picture">
                  <input type="checkbox" aria-label={`${l.id} follows weather`} checked={(l.weather ?? 0) > 0} onChange={(e) => setL(i, { weather: e.target.checked ? 1 : 0 })} /> follows weather</label>}
                {p.data?.scene?.daylight?.to === "second_picture" && <label className="block text-xs" title="Dawn with a second picture: this sound changes by this many dB while the picture goes from night to morning (rain -8, thunder -40, birds +12). 0 = no change.">
                  morning dB <input aria-label={`${l.id} morning dB`} className={`${inputCls} w-14`} type="number" min={-60} max={24} step={1} defaultValue={l.morning_db ?? 0} onBlur={(e) => { const v = Math.max(-60, Math.min(24, +e.target.value || 0)); if (v !== (l.morning_db ?? 0)) setL(i, { morning_db: v }); }} /></label>}
                {l.type === "sparse" && <div className="text-xs text-white/50">{(l.params?.samples ?? []).map((s: any) => s.name + (s.link ? ` (with ${s.link})` : "")).join(", ")}</div>}</td>
              <td><input aria-label={`${l.id} gain`} type="range" min={-48} max={0} step={1} defaultValue={l.gain_db} onMouseUp={(e) => setL(i, { gain_db: +(e.target as HTMLInputElement).value })} /> {l.gain_db}</td>
              <td><input aria-label={`${l.id} pan`} type="range" min={-1} max={1} step={0.1} defaultValue={l.pan ?? 0} onMouseUp={(e) => setL(i, { pan: +(e.target as HTMLInputElement).value })} /></td>
              <td><input className={`${inputCls} w-14`} type="number" step={0.5} defaultValue={l.variation_db ?? 1.5} onBlur={(e) => setL(i, { variation_db: +e.target.value })} /></td>
              <td className="whitespace-nowrap"><input aria-label={`${l.id} ebb depth`} className={`${inputCls} w-14`} type="number" min={0} max={24} step={1} defaultValue={l.arc_db ?? 0} onBlur={(e) => { const v = Math.max(0, Math.min(24, +e.target.value || 0)); if (v !== (l.arc_db ?? 0)) setL(i, { arc_db: v }); }} />
                <input aria-label={`${l.id} ebb period`} className={`${inputCls} w-14`} type="number" min={5} max={240} step={5} defaultValue={l.arc_period_min ?? 40} onBlur={(e) => { const v = Math.max(5, Math.min(240, +e.target.value || 40)); if (v !== (l.arc_period_min ?? 40)) setL(i, { arc_period_min: v }); }} /></td>
              <td><input aria-label={`${l.id} night change`} className={`${inputCls} w-16`} type="number" min={-60} max={0} step={1} defaultValue={l.night_db ?? 0} onBlur={(e) => { const v = Math.max(-60, Math.min(0, +e.target.value || 0)); if (v !== (l.night_db ?? 0)) setL(i, { night_db: v }); }} /></td>
              <td><input aria-label={`${l.id} outside`} className={`${inputCls} w-14`} type="number" min={0} max={1} step={0.1} defaultValue={l.outside ?? 0} onBlur={(e) => { const v = Math.max(0, Math.min(1, +e.target.value || 0)); if (v !== (l.outside ?? 0)) setL(i, { outside: v }); }} /></td>
              <td className="whitespace-nowrap"><input className={`${inputCls} w-16`} type="number" placeholder="hp" defaultValue={l.highpass_hz ?? ""} onBlur={(e) => setL(i, { highpass_hz: e.target.value ? +e.target.value : null })} />
                <input className={`${inputCls} w-16`} type="number" placeholder="lp" defaultValue={l.lowpass_hz ?? ""} onBlur={(e) => setL(i, { lowpass_hz: e.target.value ? +e.target.value : null })} /></td>
              <td><input className={`${inputCls} w-16`} type="number" defaultValue={l.seed} onBlur={(e) => setL(i, { seed: +e.target.value })} /></td>
              <td><label className="text-xs"><input type="checkbox" checked={!l.mute} onChange={(e) => setL(i, { mute: !e.target.checked })} /> in mix</label>
                {!!audio.room?.amount && <label className="ml-2 text-xs" title="Off for sounds from outside the room, like rain behind the window"><input type="checkbox" checked={!l.dry} onChange={(e) => setL(i, { dry: !e.target.checked })} /> in room</label>}</td>
              <td className="whitespace-nowrap">{stem ? <>
                <audio ref={(el) => { players.current[l.id] = el; }} src={file(stem.path, stem.id)} preload="none" loop />
                <button className="mr-1 text-xs" onClick={() => setMute({ ...mute, [l.id]: !mute[l.id] })}><Badge tone={mute[l.id] ? "bad" : "dim"}>M</Badge></button>
                <button className="text-xs" onClick={() => setSolo(solo === l.id ? null : l.id)}><Badge tone={solo === l.id ? "warn" : "dim"}>S</Badge></button></> : <span className="text-xs text-white/30">build preview</span>}</td>
              <td><details><summary className="cursor-pointer text-xs text-atmo">params</summary><JsonEdit rows={4} value={l.params ?? {}} onSave={(v) => setL(i, { params: v })} /></details>
                <Btn kind="danger" onClick={() => put(audio.layers.filter((_: any, j: number) => j !== i))}>×</Btn></td>
            </tr>);
        })}</tbody></table></div>
      {stems.length > 0 && <div className="mt-2 flex gap-2"><Btn onClick={() => all((a) => { a.currentTime = 0; a.play(); })}>▶ Play stems together</Btn><Btn onClick={() => all((a) => a.pause())}>■ Stop</Btn>
        <span className="self-center text-xs text-white/50">Mute/solo here is for listening only. Use "in mix" and the sliders to change the actual mix.</span></div>}
      <div className="mt-4 grid gap-2 border-t border-white/10 pt-3 md:grid-cols-5">
        <Field label="Licensed recording (birds, fire crackle, streams…)"><input type="file" accept="audio/*" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
        <Field label="License"><select className={inputCls} value={lic.name} onChange={(e) => setLic({ ...lic, name: e.target.value })}>
          {["CC0-1.0", "CC-BY-4.0", "pixabay-content-license", "user-owned", "CC-BY-NC-4.0", "custom"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Title / creator"><input className={inputCls} placeholder="title" value={lic.title} onChange={(e) => setLic({ ...lic, title: e.target.value })} />
          <input className={inputCls} placeholder="creator" value={lic.creator} onChange={(e) => setLic({ ...lic, creator: e.target.value })} /></Field>
        <Field label="Source URL"><input className={inputCls} value={lic.source_url} onChange={(e) => setLic({ ...lic, source_url: e.target.value })} /></Field>
        <div className="self-end"><Btn disabled={!f} onClick={async () => {
          const fd = new FormData(); fd.append("file", f!); fd.append("license", JSON.stringify({ ...lic, source: lic.source_url })); fd.append("layer_id", (f!.name.split(".")[0] || "recording").slice(0, 30));
          const r = await api.post(`/projects/${p.id}/audio/import`, fd);
          if (!r.evaluation.ok) alert("Imported, but publication is blocked until rights are clear: " + r.evaluation.issues.join("; "));
          reload();
        }}>Import as looping layer</Btn></div>
      </div>
      <SampleImport p={p} reload={reload} lic={lic} />
      <SoundLibrary p={p} reload={reload} />
    </Card>
  );
}

/** Daylight change over the whole video (night to dawn, dusk to night): laid over the finished loop in the final. */
function Daylight({ p, reload }: { p: any; reload: () => void }) {
  const scene = p.data?.scene ?? {};
  const day = scene.daylight;
  const second = day?.to === "second_picture";
  const masks = Object.keys(p.data?.animation?.masks ?? {});
  const hours = p.data?.render?.duration_hours ?? 0;
  const save = async (next: any) => {
    const { daylight: _, ...rest } = scene;
    try { await api.put(`/projects/${p.id}/config`, { scene: next ? { ...rest, daylight: next } : rest }); reload(); } catch (e: any) { alert(String(e.message ?? e)); }
  };
  const from = day?.from ?? 0.86, until = day?.until ?? 0.98;
  const clock = (f: number) => { const m = Math.round(f * hours * 60); return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`; };
  const pick = (to: string) => {
    if (!to) return save(null);
    if (to === "second_picture") return save({ to, from, until });
    save({ strength: 0.6, ...(day && !second ? day : {}), to, from, until, ...(day?.outside_mask || !masks.includes("window") ? {} : { outside_mask: "window" }) });
  };
  const pct = (key: "from" | "until", label: string) => (
    <label className="ml-2">{label} <input aria-label={`Daylight ${key}`} className={`${inputCls} w-14`} type="number" min={0} max={100} step={1} key={`${key}${day[key] ?? ""}`} defaultValue={Math.round((key === "from" ? from : until) * 100)}
      onBlur={(e) => { const v = Math.max(0, Math.min(100, +e.target.value || 0)) / 100; if (v !== (key === "from" ? from : until)) save({ ...day, [key]: v }); }} />%</label>);
  return (
    <div className="mt-2 rounded border border-white/10 p-2 text-xs">
      <label title="The picture slowly changes once over the whole video, for example from night to the first light of dawn. The loop is not rendered again for the two simple options: the change is laid over it in the full render. With a morning picture a second loop is built from that picture. The start of the video stays exactly as in the preview.">
        Daylight over the whole video <select aria-label="Daylight change" className={inputCls} value={day?.to ?? ""} onChange={(e) => pick(e.target.value)}>
          <option value="">off</option><option value="dawn">night to dawn (gets lighter)</option><option value="nightfall">dusk to night (gets darker)</option>
          <option value="second_picture">dawn with a second picture (morning image)</option></select></label>
      {day && <>
        {!second && <><label className="ml-2">strength <input aria-label="Daylight strength" type="range" min={0.1} max={1} step={0.05} key={`ds${day.strength}`} defaultValue={day.strength ?? 0.6}
          onPointerUp={(e) => { const v = +(e.target as HTMLInputElement).value; if (v !== (day.strength ?? 0.6)) save({ ...day, strength: v }); }} /> {day.strength ?? 0.6}</label>
        <label className="ml-2" title="Where you see the sky: this part changes most. Without it only the room changes a little.">sky seen through <select aria-label="Daylight outside mask" className={inputCls} value={day.outside_mask ?? ""} onChange={(e) => { const { outside_mask: _, ...rest } = day; save(e.target.value ? { ...rest, outside_mask: e.target.value } : rest); }}>
          <option value="">(no mask)</option>{masks.map((m) => <option key={m}>{m}</option>)}</select></label></>}
        {pct("from", "starts at")}{pct("until", "ends at")}
        <div className="mt-1 text-white/50">Changes between {clock(from)} and {clock(until)} of the {+hours.toFixed(2)} h video, never in the first 15 minutes. It becomes part of the preview approval.
          {second ? " A night loop and a morning loop are built with the same movement; the full video fades from one to the other. Set a different strength per effect (\"morning ×\") and per sound (\"morning dB\") below."
            : ` Rebuild the preview (sound only is enough) to see a sample. The full render takes longer: about ${Math.round((until - from) * hours * 60)} min of video is encoded again.`}</div>
        {second && <MorningPicture p={p} reload={reload} />}</>}
    </div>
  );
}

/** Dawn with a second picture: the morning image (import, alignment, approval) and the cost before building. */
function MorningPicture({ p, reload }: { p: any; reload: () => void }) {
  const [f, setF] = useState<File | null>(null);
  const [lic, setLic] = useState("user-owned");
  const [ai, setAi] = useState(false);
  const [msg, setMsg] = useState("");
  const [pos, setPos] = useState(50);
  const [show, setShow] = useState<number | null>(null);
  const [est, setEst] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const night = p.assets.find((a: any) => a.kind === "image" && a.role === "approved");
  const list = p.assets.filter((a: any) => a.kind === "morning_image" && a.meta?.aligned_to === night?.id).reverse();
  const others = p.assets.filter((a: any) => a.kind === "image" && a.role !== "approved");
  const cur = list.find((a: any) => a.id === (show ?? p.data.morning_image_asset_id)) ?? list[0];
  const fail = (e: any) => setMsg(String(e.message ?? e));
  const gb = (b?: number | null) => b == null ? "?" : b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`;
  const mins = (s?: number | null) => s == null ? "not recorded" : s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`;
  const tone = (al: any) => al?.blocks_build ? "bad" : (al?.score ?? 0) < 0.7 ? "warn" : "ok";
  return (
    <div className="mt-2 border-t border-white/10 pt-2">
      <div className="mb-1 font-semibold">Morning version of the image</div>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="The same scene in the morning"><input aria-label="Morning image file" type="file" accept="image/*" onChange={(e) => setF(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
        <Field label="Licence"><select aria-label="Morning image licence" className={inputCls} value={lic} onChange={(e) => setLic(e.target.value)}>
          {["user-owned", "CC0-1.0", "CC-BY-4.0", "pixabay-content-license", "custom"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <label><input type="checkbox" checked={ai} onChange={(e) => setAi(e.target.checked)} /> made with AI</label>
        <Btn disabled={!f} onClick={async () => {
          const fd = new FormData(); fd.append("file", f!); fd.append("license", JSON.stringify({ name: lic, ai_generated: ai, commercial_use: lic !== "custom" }));
          try { const r = await api.post(`/projects/${p.id}/morning-image/import`, fd); setShow(r.id); setMsg(""); setF(null); reload(); } catch (e) { fail(e); } }}>Import and line up</Btn>
        {others.length > 0 && <select aria-label="Morning image from candidates" className={inputCls} value="" onChange={async (e) => {
          if (!e.target.value) return;
          try { const r = await api.post(`/projects/${p.id}/morning-image/from/${e.target.value}`, {}); setShow(r.id); setMsg(""); reload(); } catch (x) { fail(x); } }}>
          <option value="">or use an image that is already in this project…</option>{others.map((a: any) => <option key={a.id} value={a.id}>image #{a.id} ({a.width}×{a.height})</option>)}</select>}
      </div>
      {msg && <div className="mt-1 text-rose-300">{msg}</div>}
      {list.length > 1 && <div className="mt-1">Versions: {list.map((a: any) => <button key={a.id} className={`mr-2 underline ${a.id === cur?.id ? "text-gold" : ""}`} onClick={() => setShow(a.id)}>#{a.id} ({Math.round((a.meta?.alignment?.score ?? 0) * 100)}%)</button>)}</div>}
      {cur && night && <div className="mt-2 grid gap-2 lg:grid-cols-2">
        <div>
          <div className="relative select-none">
            <img alt="Morning image, lined up" className="w-full rounded" src={file(cur.path, cur.id)} />
            <img alt="Night image" className="absolute inset-0 h-full w-full rounded" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} src={file(night.path, night.id)} />
            <div className="pointer-events-none absolute inset-y-0 w-px bg-gold" style={{ left: `${pos}%` }} />
            <span className="pointer-events-none absolute left-1 top-1 rounded bg-black/60 px-1 text-[11px]">night</span>
            <span className="pointer-events-none absolute right-1 top-1 rounded bg-black/60 px-1 text-[11px]">morning</span>
          </div>
          <input aria-label="Night and morning divider" type="range" min={0} max={100} value={pos} onChange={(e) => setPos(+e.target.value)} className="w-full" />
        </div>
        <div className="space-y-1">
          <div>Alignment: <Badge tone={tone(cur.meta?.alignment)}>{Math.round((cur.meta?.alignment?.score ?? 0) * 100)}% of the edges match</Badge>
            <span className="text-white/50"> needed: {Math.round((cur.meta?.alignment?.threshold ?? 0.55) * 100)}%. An estimate from the edges of walls, window and furniture; move the slider across them to check by eye.</span></div>
          <div className="text-white/50">{cur.meta?.alignment?.warped ? `Lined up automatically: moved ${cur.meta.alignment.shift_px?.[0]} / ${cur.meta.alignment.shift_px?.[1]} px, scale ${cur.meta.alignment.scale} (before: ${Math.round((cur.meta.alignment.before_alignment ?? 0) * 100)}%).` : "It already lines up: no correction was needed."} Your imported file is kept as it is.</div>
          {cur.meta?.alignment?.blocks_build ? <div className="text-rose-300">The build is blocked: the shapes differ too much, so halfway the change you would see double edges. Use a morning picture made from the same image.</div>
            : cur.id === p.data.morning_image_asset_id && p.morning_image_approved ? <Badge tone="ok">approved as the morning image</Badge>
            : <Btn onClick={async () => { try { await api.post(`/projects/${p.id}/morning-image/${cur.id}/approve`, {}); setMsg(""); reload(); } catch (e) { fail(e); } }}>Approve as the morning image</Btn>}
          <div className="pt-1"><Btn disabled={busy} title="Measures the speed of the cross-fade on this computer for about 2 seconds. Do not press it while a build is running: the number would be too low." onClick={async () => { setBusy(true); try { setEst(await api.get(`/projects/${p.id}/dawn/estimate`)); } catch (e) { fail(e); } setBusy(false); }}>Estimate extra time and disk space</Btn></div>
          {est && (est.plan ? <div className="text-white/70">
            Morning loop: {est.morning_loop_current ? "already built from these settings" : `about as long as the night loop took (${mins(est.loop_seconds_measured)}), ${gb(est.loop_bytes)}`}.
            {!est.night_loop_current && " The night loop is built too (it is missing or older than the settings)."}
            {" "}Cross-fade in the full render: {Math.round(est.crossfade_video_s / 60)} min of video at {est.crossfade_fps_measured} frames/s measured just now, so about {mins(est.crossfade_seconds)}; it needs {gb(est.crossfade_bytes)} while rendering.
            {" "}Extra disk space in total: about {gb(est.extra_disk_bytes)}. Estimates: detailed pictures encode slower.</div>
            : <div className="text-amber-200">The video is too short for the change to start (it never starts in the first 15 minutes).</div>)}
        </div>
      </div>}
    </div>
  );
}

/** Recordings already imported in other projects: reuse one here with its licence record. */
function SoundLibrary({ p, reload }: { p: any; reload: () => void }) {
  const [list, setList] = useState<any[]>([]);
  const [pick, setPick] = useState("");
  const [msg, setMsg] = useState("");
  useEffect(() => { api.get(`/library/sounds?exclude_project=${p.id}`).then((r: any) => { setList(r); setPick(r[0] ? String(r[0].asset_id) : ""); }).catch(() => {}); }, [p.id]);
  const cur = list.find((x) => String(x.asset_id) === pick);
  if (!list.length) return null;
  const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  return (
    <div className="mt-3 flex flex-wrap items-end gap-2 border-t border-white/10 pt-3 text-xs">
      <Field label="Reuse a recording from another project (a real fire or rain recording sounds better than the built-in one)">
        <select aria-label="Library sound" className={inputCls} value={pick} onChange={(e) => setPick(e.target.value)}>
          {list.map((x) => <option key={x.asset_id} value={x.asset_id}>{x.title || x.file} · {x.one_off ? "one-off" : "loop"} · {mmss(x.duration_s ?? 0)} · {x.license ?? "no licence"} · from {x.project_id}</option>)}</select></Field>
      <Btn disabled={!cur} onClick={() => api.post(`/projects/${p.id}/audio/use`, { asset_id: +pick }).then((r: any) => {
        setMsg(`Added as "${r.layer_id}", with its licence record.${r.evaluation && r.evaluation.ok === false ? " Publication is blocked until its rights are clear: " + (r.evaluation.issues ?? []).join("; ") : ""}`); reload(); }).catch((e: any) => setMsg(String(e.message ?? e)))}>Add to this project</Btn>
      {cur && !cur.commercial_ok && <Badge tone="warn">rights not clear for publishing</Badge>}
      {msg && <span className="text-amber-200">{msg}</span>}
    </div>
  );
}

async function copyText(text: string) {
  try { await navigator.clipboard.writeText(text); return; } catch { /* not allowed: fall back below */ }
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("The browser did not allow copying");
}

function ReviewPromptButton({ pid }: { pid: string }) {
  const [mode, setMode] = useState<"review" | "apply">("review");
  const [toast, setToast] = useState<{ text: string; ok: boolean } | null>(null);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 3500); return () => clearTimeout(t); }, [toast]);
  return (
    <span className="relative inline-flex items-center gap-1">
      <select aria-label="Review prompt mode" className={inputCls} value={mode} onChange={(e) => setMode(e.target.value as any)}
        title="Review: the AI only reports. Apply: it may change the config and rebuild the preview (never approve or render).">
        <option value="review">Review</option><option value="apply">Apply</option></select>
      <Btn title="Copy a prompt for Claude in Chrome with this project's facts filled in; paste it on this tab"
        onClick={async () => {
          try {
            const r = await api.get(`/projects/${pid}/review-prompt?mode=${mode}`);
            await copyText(r.prompt);
            setToast({ text: `${mode === "apply" ? "Apply" : "Review"} prompt copied (${r.prompt.length.toLocaleString()} characters)`, ok: true });
          } catch (x: any) { setToast({ text: `Could not copy: ${x.message ?? x}`, ok: false }); }
        }}>Copy AI review prompt</Btn>
      {toast && <span role="status" className={`absolute right-0 top-full z-20 mt-1 whitespace-nowrap rounded-md px-2 py-1 text-xs shadow ${toast.ok ? "bg-emerald-800 text-white" : "bg-red-800 text-white"}`}>{toast.text}</span>}
    </span>
  );
}

function PreviewStage({ p, reload }: { p: any; reload: () => void }) {
  const prev = p.assets.filter((a: any) => a.kind === "preview").at(-1);
  const dawnClip = p.data?.scene?.daylight?.to === "second_picture" ? p.assets.filter((a: any) => a.kind === "dawn_change").at(-1) : null;
  const daySample = p.data?.scene?.daylight ? p.assets.filter((a: any) => a.kind === "daylight_sample").at(-1) : null;
  const quick = p.assets.filter((a: any) => a.kind === "quick_preview").at(-1);
  const qa = p.data.qa_auto;
  const qaCurrent = qa && qa.preview_hash === p.data.preview_hash;
  const qaBlocks = Boolean(qaCurrent && qa.blocking);
  const mix = p.assets.filter((a: any) => a.kind === "audio_mix").at(-1);
  const loop = p.data.loop_check;
  const stale = prev && p.data.preview_hash && p.state !== "PREVIEW_READY" && !p.preview_approved;
  return (
    <Card title="5 · Representative preview" actions={<>
      <ReviewPromptButton pid={p.id} />
      <Btn title="Runs the automatic checks (loop point, visible effects, masks, picture and sound together) on the current settings in a minute or two, without building a preview. Changes nothing."
        onClick={() => api.post(`/projects/${p.id}/qa-check`).then(reload)}>Check now (no build)</Btn>
      <Btn title="Renders 6 s at full resolution and re-encodes it at about the bitrate YouTube uses for this resolution (an estimate). Shows what is left of rain, dust and dark gradients, side by side. A few minutes; changes nothing."
        onClick={() => api.post(`/projects/${p.id}/youtube-check`).then(reload)}>YouTube check</Btn>
      <Btn title="10 s at half resolution in about a minute: check effects and sound before the full build"
        onClick={() => api.post(`/projects/${p.id}/quick-preview`).then(reload)}>Quick check (10 s)</Btn>
      <Btn title="One whole loop at half resolution with every effect and the sound: good enough to judge the look; not approvable"
        onClick={() => api.post(`/projects/${p.id}/quick-preview`, { full_loop: true }).then(reload)}>Fast preview (half res, one loop)</Btn>
      <Btn onClick={() => api.post(`/projects/${p.id}/preview`, { parts: ["visual", "audio"] }).then(reload)}>Build preview ({p.data.render.loop_seconds} s, one loop)</Btn>
      <Btn onClick={() => api.post(`/projects/${p.id}/preview`, { parts: ["audio"] }).then(reload)}>Rebuild audio only</Btn>
      <Btn onClick={() => api.post(`/projects/${p.id}/preview`, { parts: ["visual"] }).then(reload)}>Rebuild visuals only</Btn>
      <Btn onClick={() => api.post(`/projects/${p.id}/preview`, { parts: ["audio"], seconds: 600 }).then(reload)} title="Check variation and loop points">Long audio check (10 min)</Btn>
      {p.state === "PREVIEW_READY" && <Btn kind="primary" disabled={qaBlocks}
        title={qaBlocks ? "Fix the blocking QA checks first (see the QA table)" : undefined}
        onClick={() => api.post(`/projects/${p.id}/preview/approve`).then(reload)}>Approve preview</Btn>}</>}>
      {quick && <div className="mb-3"><div className="mb-1 text-xs text-atmo">{(quick.duration_s ?? 10) > 10 ? `Fast preview (${quick.duration_s} s` : "Quick check (10 s"}, half resolution, not approvable) · {new Date(quick.created_at).toLocaleTimeString()}</div>
        <video key={quick.id} controls loop className="w-full max-w-xl rounded" src={file(quick.path, quick.id)} /></div>}
      {daySample && <div className="mb-3 rounded border border-white/10 p-2 text-xs">
        {p.data.scene.daylight.to === "second_picture" ? <>
          <div className="mb-1">Dawn with a second picture. Approving the preview approves this change too.
            {daySample.meta?.starts_s != null && <span className="text-white/50"> In the {(daySample.meta.video_s / 3600).toFixed(1)} h video it runs from {Math.round(daySample.meta.starts_s / 60)} min to {Math.round(daySample.meta.ends_s / 60)} min.</span>}</div>
          {dawnClip && <><div className="text-white/50">The whole change in 30 seconds (the loop plays at normal speed, only the light is sped up):</div>
            <video key={dawnClip.id} controls loop muted className="mb-2 w-full max-w-3xl rounded" src={file(dawnClip.path, dawnClip.id)} /></>}
          <div className="text-white/50">The change at 0, 25, 50, 75 and 100%:</div>
          <img alt="Dawn change at 0, 25, 50, 75 and 100 percent" className="w-full rounded" src={file(daySample.path, daySample.id)} />
          {[...(p.data.dawn_check?.items ?? []), ...(p.data.dawn_check?.final_items ?? [])].map((it: any) => (
            <div key={it.check} className="mt-1"><Badge tone={it.status === "pass" ? "ok" : it.status === "warn" ? "warn" : "bad"}>{it.status}</Badge> {it.check}
              <span className="text-white/50"> · {it.measured}{it.kind === "heuristic" ? " (estimate)" : ""}{it.detail ? ` · ${it.detail}` : ""}</span></div>))}
          {p.data.dawn_check?.loop_check_morning && <div className="mt-1"><Badge tone={p.data.dawn_check.loop_check_morning.seamless ? "ok" : "bad"}>{p.data.dawn_check.loop_check_morning.seamless ? "pass" : "fail"}</Badge> Morning loop boundary is seamless</div>}
        </> : <>
          <div className="mb-1">Daylight change ({p.data.scene.daylight.to === "dawn" ? "night to dawn" : "dusk to night"}): the picture at the start, halfway the change and at the end. Approving the preview approves this too.
            {daySample.meta?.starts_s != null && <span className="text-white/50"> In the {(daySample.meta.video_s / 3600).toFixed(1)} h video it changes from {Math.round(daySample.meta.starts_s / 60)} min to {Math.round(daySample.meta.ends_s / 60)} min.</span>}</div>
          <img alt="Daylight change: start, halfway, end" className="w-full rounded" src={file(daySample.path, daySample.id)} /></>}</div>}
      {prev ? <div className="grid gap-3 lg:grid-cols-3">
        <video key={prev.id} controls loop className="w-full rounded lg:col-span-2" src={file(prev.path, prev.id)} />
        <div className="flex flex-col gap-2 text-sm">
          {p.preview_approved ? <Badge tone="ok">approved for this configuration</Badge> : stale ? <Badge tone="warn">configuration changed: rebuild</Badge> : <Badge tone="warn">awaiting approval</Badge>}
          {loop && <div>Loop boundary: <Badge tone={loop.seamless ? "ok" : "bad"}>{loop.seamless ? "seamless" : "visible jump"}</Badge>
            <div className="text-xs text-white/50">jump {loop.boundary_diff} vs typical {loop.typical_diff} (ratio {loop.ratio})</div></div>}
          {mix?.meta?.loudness && <div>Preview loudness: {mix.meta.loudness.integrated_lufs} LUFS · peak {mix.meta.loudness.true_peak_db} dBTP<div className="text-xs text-white/50">master gain {mix.meta.gain_db} dB (seeded, reproduced exactly in the final render)</div></div>}
          {mix && <audio controls src={file(mix.path, mix.id)} className="w-full" />}
          {p.data.audio_check && <AudioCheck c={p.data.audio_check} p={p} reload={reload} />}
        </div>
      </div> : <p className="text-sm text-white/50">Build a preview to hear and see the scene. The full render is locked until a preview is approved.</p>}
      {p.data.qa_check && (p.qa_check_current
        ? <div><div className="mt-3 text-xs text-atmo">Check without build · {new Date(p.data.qa_check.built_at).toLocaleString()} · same checks the preview build runs on the picture; the sound levels are only checked in a build</div>
            <QaTable qa={p.data.qa_check} /></div>
        : <p className="mt-3 text-xs text-white/50">The last "Check now" was for other settings. Run it again.</p>)}
      {p.data.youtube_check && (() => { const y = p.data.youtube_check; const clip = p.assets.filter((a: any) => a.kind === "youtube_check").at(-1);
        const icon: Record<string, string> = { ok: "✓", warn: "!", error: "✗" }; const color: Record<string, string> = { ok: "text-emerald-300", warn: "text-amber-200", error: "text-rose-300" };
        return <div className="mt-4 rounded-md border border-white/10 p-3 text-xs" aria-label="YouTube check">
          <div className="mb-1 flex flex-wrap items-center gap-2 text-sm font-medium">After YouTube's compression <Badge tone="info">estimate</Badge>
            <span className="text-xs font-normal text-white/50">{y.seconds} s from {y.start_s}s at {y.height}p, re-encoded as {y.codec} at about {(y.kbps / 1000).toFixed(1)} Mbit/s · {new Date(y.built_at).toLocaleString()}
              {y.preview_hash !== p.data.preview_hash && p.data.preview_hash ? " · for other settings than the built preview" : ""}</span></div>
          <ul>{y.items.map((i: any, k: number) => <li key={k} className={color[i.level]}>{icon[i.level]} {i.check}{i.detail && <span className="text-white/50">: {i.detail}</span>}</li>)}</ul>
          {clip && <div className="mt-2"><div className="mb-1 text-white/50">Left: the Studio's picture. Right: after the simulated compression. Real pixels, not scaled{y.shown ? `, around "${y.shown}"` : ""}. Watch it full screen.</div>
            <video key={clip.id} controls loop muted className="max-w-full rounded" src={file(clip.path, clip.id)} /></div>}
          <div className="mt-1 text-white/40">The bitrate is a rough estimate of what YouTube serves, not its real encoder. The measurements are real for this simulation. Use it as a warning light.</div>
        </div>; })()}
      {qaCurrent && <div>{p.data.qa_check && p.qa_check_current && <div className="mt-3 text-xs text-atmo">Checks of the built preview</div>}<QaTable qa={qa} /></div>}
    </Card>
  );
}

function QaTable({ qa }: { qa: any }) {
  const [all, setAll] = useState(false);
  const tone: Record<string, string> = { pass: "ok", warn: "warn", fail: "bad", "n/a": "dim" };
  const fails = qa.items.filter((i: any) => i.status === "fail");
  const shown = all ? qa.items : qa.items.filter((i: any) => i.status !== "pass" && i.status !== "n/a");
  return (
    <div className="mt-4 rounded-md border border-white/10 p-3" aria-label="Automatic QA">
      <div className="mb-2 flex flex-wrap items-center gap-2 text-sm font-medium">
        Automatic QA <Badge tone={qa.blocking ? "bad" : fails.length ? "warn" : "ok"}>
          {qa.blocking ? `${qa.items.filter((i: any) => i.blocking).length} blocking: approval locked` : "no blocking problems"}</Badge>
        <span className="text-xs text-white/50">{qa.items.filter((i: any) => i.status === "pass").length} passed · {qa.items.filter((i: any) => i.status === "warn").length} warnings · {fails.length} failed
          {qa.visual_reused ? " · visual checks reused (visuals unchanged)" : ""}</span>
        <button className="ml-auto text-xs text-gold hover:underline" onClick={() => setAll(!all)}>{all ? "Show problems only" : "Show all checks"}</button>
      </div>
      {shown.length === 0 ? <p className="text-xs text-emerald-300">All checks passed. Now watch and listen to the preview yourself.</p> :
        <div className="overflow-x-auto"><table><thead><tr><th>Check</th><th>Result</th><th>Measured</th><th>Target</th><th>Note</th></tr></thead><tbody>
          {shown.map((i: any, k: number) => (
            <tr key={k}><td>{i.check}</td><td><Badge tone={tone[i.status]}>{i.status}{i.blocking ? " · blocking" : ""}</Badge></td>
              <td>{i.measured ?? "–"}</td><td className="text-white/60">{i.target ?? "–"}</td><td className="text-xs text-white/60">{i.detail ?? ""}</td></tr>))}
        </tbody></table></div>}
      {qa.crops?.length > 0 && <div className="mt-3 flex flex-wrap gap-2">
        {qa.crops.map((c: any) => <figure key={c.path} className="text-center text-[11px] text-white/50">
          <img alt={`Zoom: ${c.effect}`} src={file(c.path)} className="h-32 rounded border border-white/10" />
          <figcaption>{c.effect} · {c.t}s</figcaption></figure>)}</div>}
    </div>
  );
}

function AudioCheck({ c, p, reload }: { c: any; p: any; reload: () => void }) {
  const [done, setDone] = useState("");
  const layers: any[] = p.data.audio?.layers ?? [];
  // an advice still applies when the layer exists and does not have that value yet
  const open = (f: any) => { const l = layers.find((x) => x.id === f?.layer); return l && Object.entries(f.set).some(([k, v]) => l[k] !== v); };
  const apply = (f: any) => confirmThen(`${f.label} on the sound layer "${f.layer}"? The settings as they are now are kept under "Undo". Rebuild the audio afterwards; an approved preview will need a new approval.`,
    () => api.put(`/projects/${p.id}/config`, { audio: { ...p.data.audio, layers: layers.map((l) => l.id === f.layer ? { ...l, ...f.set } : l) } })
      .then(() => { setDone(`Done: ${f.label.toLowerCase()} on "${f.layer}". Use "Rebuild audio only" to hear and measure it.`); reload(); }).catch((e: any) => setDone(String(e.message ?? e))));
  const tone = c.verdict === "ready" ? "ok" : c.verdict === "check" ? "warn" : "bad";
  const icon: Record<string, string> = { ok: "✓", warn: "!", error: "✗" };
  const color: Record<string, string> = { ok: "text-emerald-300", warn: "text-amber-200", error: "text-rose-300" };
  return (
    <div className="rounded-md border border-white/10 p-2 text-xs" aria-label="Audio check">
      <div className="mb-1 flex items-center gap-2 text-sm font-medium">Audio check <Badge tone={tone}>{c.verdict_text}</Badge></div>
      <ul>{c.items.map((i: any, k: number) => (
        <li key={k} className={color[i.level]}>{icon[i.level]} {i.check}{i.detail && <span className="text-white/50">: {i.detail}</span>}
          {i.fix && open(i.fix) && <button className="ml-2 rounded border border-gold/50 px-1.5 text-gold hover:bg-gold/10" onClick={() => apply(i.fix)}>{i.fix.label}</button>}</li>))}</ul>
      {done && <div className="mt-1 text-amber-200">{done}</div>}
      {c.layers?.length > 0 && <table className="mt-2"><thead><tr><th>Layer</th><th>LUFS in mix</th><th>vs main</th><th title="Loudest 3 seconds (K-weighted) and when">Loudest 3 s</th><th title="Loudest 3 s against the always-present sound">vs bed</th><th title="Energy below 30 Hz: not heard, but uses headroom">&lt; 30 Hz</th></tr></thead><tbody>
        {c.layers.map((l: any) => <tr key={l.id}><td>{l.id} {l.main && <Badge tone="info">main</Badge>}</td><td>{l.lufs_in_mix ?? "silent"}</td>
          <td>{l.vs_main_db != null ? `${l.vs_main_db > 0 ? "+" : ""}${l.vs_main_db} dB` : "–"}</td>
          <td>{l.st_max_lufs != null ? `${l.st_max_lufs} at ${Math.floor(l.st_max_at_s / 60)}:${String(Math.floor(l.st_max_at_s % 60)).padStart(2, "0")}` : "–"}</td>
          <td>{l.st_vs_bed_db != null ? `${l.st_vs_bed_db > 0 ? "+" : ""}${l.st_vs_bed_db} dB` : "–"}</td><td>{l.below_30hz_pct != null ? `${l.below_30hz_pct}%` : "–"}</td></tr>)}
      </tbody></table>}
      <div className="mt-1 text-white/40">Sample peak {c.metrics.sample_peak_db} dBFS · measured {c.built_at ? new Date(c.built_at).toLocaleString() : ""}. Numbers can't judge how it sounds: always listen too.</div>
    </div>
  );
}

function RenderStage({ p, reload }: { p: any; reload: () => void }) {
  const [dur, setDur] = useState(p.data.render.duration_hours * 3600);
  const est = p.estimated_output_bytes ? p.estimated_output_bytes * dur / (p.data.render.duration_hours * 3600) : null;
  const final = p.assets.find((a: any) => a.kind === "final_video" && a.role === "selected");
  return (
    <Card title="6 · Full render" actions={<>
      <select aria-label="Duration" className={inputCls} value={dur} onChange={(e) => setDur(+e.target.value)}>
        {DURATIONS.map(([l, s]) => <option key={s} value={s}>{l}</option>)}</select>
      <Btn kind="primary" onClick={() => confirmThen(`Start a ${(dur / 3600).toFixed(2)} h render? Estimated size ${fmtBytes(est)}.`, () => api.post(`/projects/${p.id}/render`, { duration_s: dur }).then(reload))}>Render</Btn></>}>
      <div className="text-sm">Estimated output: {fmtBytes(est)} · free disk: {fmtBytes(p.disk_free_bytes)} {est && p.disk_free_bytes < est * 1.2 && <Badge tone="bad">not enough space</Badge>}</div>
      <p className="text-xs text-white/50">The approved visual master is looped by stream copy (no re-encode); audio is synthesized in 1 s chunks and streamed to the encoder, so memory use stays flat for 8 h videos.</p>
      {final && <div className="mt-2 text-sm">Final: {final.path} ({fmtBytes(final.size_bytes)}, {(final.duration_s / 3600).toFixed(2)} h, rendered in {final.meta.render_seconds}s)</div>}
    </Card>
  );
}

function QaList({ title, r }: { title: string; r: any }) {
  return (
    <div><div className="mb-1 text-sm font-medium">{title} <Badge tone={r.status === "pass" ? "ok" : r.status === "warn" ? "warn" : "bad"}>{r.status}</Badge></div>
      <ul className="text-xs">
        {r.errors.map((c: any, i: number) => <li key={"e" + i} className="text-rose-300">✗ {c.check} {c.detail && <span className="text-white/40">{JSON.stringify(c.detail)}</span>}</li>)}
        {r.warnings.map((c: any, i: number) => <li key={"w" + i} className="text-amber-200">! {c.check} {c.detail && <span className="text-white/40">{JSON.stringify(c.detail)}</span>}</li>)}
        {r.passed.map((c: any, i: number) => <li key={"p" + i} className="text-emerald-300/80">✓ {c.check}</li>)}
      </ul></div>
  );
}

function Review({ p, thumbs, reload }: { p: any; thumbs: any[]; reload: () => void }) {
  const d = p.data;
  const [meta, setMeta] = useState(d.metadata);
  useEffect(() => setMeta(d.metadata), [d.metadata?.title]);
  const final = p.assets.find((a: any) => a.kind === "final_video" && a.role === "selected");
  return (
    <>
      <Card title="7 · Quality assurance">
        <div className="grid gap-4 md:grid-cols-2"><QaList title="Technical" r={d.qa_technical} />{d.qa_creative && <QaList title="Creative & rights" r={d.qa_creative} />}</div>
        {final && final.duration_s <= 600 && <video controls className="mt-3 w-full max-w-xl rounded" src={file(final.path, final.id)} />}
      </Card>
      <Card title="8 · Thumbnail" actions={<label className="text-xs">text position <select aria-label="Thumbnail text position" className={inputCls}
          value={p.data.thumbnail_text_position ?? "auto"} onChange={(e) => api.post(`/projects/${p.id}/thumbnails/regenerate`, { position: e.target.value }).then(reload)}>
          {["auto", "top-left", "top-center", "top-right", "bottom-left", "bottom-center", "bottom-right"].map((x) => <option key={x}>{x}</option>)}</select></label>}>
        <div className="grid gap-3 md:grid-cols-3">
          {thumbs.map((t) => (
            <figure key={t.id} className={`rounded-lg border p-1 ${t.role === "selected" ? "border-gold" : "border-white/10"}`}>
              <img alt={t.meta?.note} src={file(t.path, t.id)} className="w-full rounded" />
              <div className="mt-1 flex items-center gap-2">
                <img alt="small size preview" src={file(t.path.replace(".jpg", "_small.jpg"), t.id)} className="w-24 rounded" />
                <img alt="tiny size preview" src={file(t.path.replace(".jpg", "_small.jpg"), t.id)} className="w-12 rounded" />
                {t.role === "selected" ? <Badge tone="ok">selected</Badge> : <Btn onClick={() => api.post(`/projects/${p.id}/thumbnails/${t.id}/select`).then(reload)}>Select</Btn>}
              </div>
              <figcaption className="text-[11px] text-white/50">{t.meta?.note} · {fmtBytes(t.size_bytes)}</figcaption>
            </figure>))}
        </div>
        <p className="mt-2 text-xs text-white/40">No A/B results exist yet; selection is your judgment.</p>
      </Card>
      <Card title="9 · Metadata (SEO)" actions={<Btn onClick={async () => {
        const approved = ["APPROVED", "READY_FOR_UPLOAD", "UPLOADED_PRIVATE", "PUBLISH_APPROVED", "SCHEDULED", "PUBLISHED"].includes(p.state);
        const save = async (reopen: boolean) => { const r = await api.put(`/projects/${p.id}/metadata${reopen ? "?reopen_final=true" : ""}`, meta); setMeta(r.metadata); reload(); };
        if (!approved) return save(false);
        await confirmThen("The final is already approved, and that approval includes the metadata.\n\nSaving these changes reopens the final review: you'll need to approve the final again before export or upload.\n\nSave anyway?", () => save(true));
      }}>Save</Btn>}>
        {meta && <div className="grid gap-3 lg:grid-cols-2">
          <div className="flex flex-col gap-2">
            <Field label={`Title (${meta.title.length}/100)`}><input className={inputCls} value={meta.title} onChange={(e) => setMeta({ ...meta, title: e.target.value })} /></Field>
            <div className="flex flex-col gap-1 text-xs">{meta.title_candidates.map((t: string) => <button key={t} className="text-left text-atmo hover:text-gold" onClick={() => setMeta({ ...meta, title: t })}>↳ {t}</button>)}</div>
            <Field label="Tags (comma separated)"><input className={inputCls} value={meta.tags.join(", ")} onChange={(e) => setMeta({ ...meta, tags: e.target.value.split(",").map((s) => s.trim()).filter(Boolean) })} /></Field>
            <div className="text-xs">Playlist: {meta.playlist ?? "–"} · category {meta.category_id} · language {meta.language}</div>
            <div className="text-xs">Disclosure: {meta.synthetic_disclosure?.reason} {meta.synthetic_disclosure?.contains_synthetic_media_flag && <Badge tone="warn">altered/synthetic flag recommended</Badge>}</div>
          </div>
          <Field label="Description"><textarea className={`${inputCls} font-mono text-xs`} rows={14} value={meta.description} onChange={(e) => setMeta({ ...meta, description: e.target.value })} /></Field>
        </div>}
        {d.metadata_errors?.length > 0 && <ul className="mt-2 text-xs text-rose-300">{d.metadata_errors.map((e: string) => <li key={e}>{e}</li>)}</ul>}
      </Card>
      <Card title="10 · Approve, export & publish">
        <div className="flex flex-wrap gap-2">
          {p.state === "FINAL_REVIEW" && <Btn kind="primary" onClick={() => api.post(`/projects/${p.id}/approve-final`).then(reload)}>Approve final content</Btn>}
          {["APPROVED", "READY_FOR_UPLOAD", "UPLOADED_PRIVATE", "PUBLISHED", "SCHEDULED"].includes(p.state) && <Btn onClick={async () => { const r = await api.post(`/projects/${p.id}/export`); alert(`Package written to workspace/${r.export_dir}`); reload(); }}>Export YouTube upload package</Btn>}
          {p.state === "READY_FOR_UPLOAD" && p.publisher === "youtube" && <Btn kind="primary" onClick={() => confirmThen("Upload as PRIVATE to the configured channel?", () => api.post(`/projects/${p.id}/upload`).then(reload))}>Upload privately</Btn>}
          {p.state === "READY_FOR_UPLOAD" && p.publisher !== "youtube" && <span className="text-xs text-amber-200">
            YouTube upload is not connected (publisher: {p.publisher ?? "mock"}), so nothing is uploaded from here. Upload the exported package
            in YouTube Studio, or connect the channel (docs/YOUTUBE_SETUP.md) and set Providers → youtube_publisher to "youtube".</span>}
          {p.state === "UPLOADED_PRIVATE" && <PublishControls p={p} reload={reload} />}
        </div>
        {d.export_dir && <p className="mt-2 text-xs text-white/50">Package: workspace/{d.export_dir} (MP4, thumbnail, title, description, tags, manifest, CHECKLIST.md)</p>}
        {d.youtube_video_id && <p className="mt-1 text-sm">YouTube video: {d.youtube_video_id}</p>}
      </Card>
    </>
  );
}

function PublishControls({ p, reload }: { p: any; reload: () => void }) {
  const [at, setAt] = useState("");
  return (
    <div className="flex flex-wrap items-end gap-2">
      <Btn kind="danger" onClick={() => confirmThen("Make this video PUBLIC now?", () => api.post(`/projects/${p.id}/publish`, { mode: "public", confirm: true }).then(reload))}>Publish publicly</Btn>
      <Field label="or schedule (local time)"><input type="datetime-local" className={inputCls} value={at} onChange={(e) => setAt(e.target.value)} /></Field>
      <Btn disabled={!at} onClick={() => confirmThen(`Schedule publication for ${at}?`, () => api.post(`/projects/${p.id}/publish`, { mode: "schedule", publish_at: new Date(at).toISOString(), confirm: true }).then(reload))}>Schedule</Btn>
    </div>
  );
}

function Provenance({ p, reload }: { p: any; reload: () => void }) {
  const [open, setOpen] = useState(false);
  return (
    <Card title="Provenance, approvals & history" actions={<><Btn onClick={() => setOpen(!open)}>{open ? "Hide" : "Show"}</Btn><a className="self-center text-sm text-gold hover:underline" href={`/api/projects/${p.id}/manifest`} target="_blank" rel="noreferrer">Manifest JSON</a></>}>
      {open && <div className="grid gap-4 xl:grid-cols-2">
        <div className="overflow-x-auto"><table><thead><tr><th>Asset</th><th>Role</th><th>Provider / model</th><th>License</th><th>SHA-256</th><th>Cost</th></tr></thead><tbody>
          {p.assets.map((a: any) => <tr key={a.id}><td>{a.kind} #{a.id}</td><td>{a.role}</td><td>{a.provider} {a.model && <span className="text-white/40">/ {a.model}</span>}</td>
            <td><LicenseCell a={a} reload={reload} /></td><td className="font-mono text-[10px]">{a.sha256?.slice(0, 12)}</td><td>{eur(a.cost_eur)}</td></tr>)}
        </tbody></table></div>
        <div>
          <table><thead><tr><th>Approval</th><th>Decision</th><th>Valid</th><th>When</th></tr></thead><tbody>
            {p.approvals.map((a: any) => <tr key={a.id}><td>{a.stage}</td><td>{a.decision}</td><td>{a.valid ? "yes" : <span className="text-white/40">no</span>}</td><td className="text-white/50">{new Date(a.at).toLocaleString()} {a.note}</td></tr>)}
          </tbody></table>
          <table className="mt-3"><thead><tr><th>Transition</th><th>By</th><th>Note</th></tr></thead><tbody>
            {p.transitions.map((t: any) => <tr key={t.id}><td>{t.from_state} → {t.to_state}</td><td>{t.actor}</td><td className="text-white/50">{t.note}</td></tr>)}
          </tbody></table>
        </div>
      </div>}
    </Card>
  );
}
