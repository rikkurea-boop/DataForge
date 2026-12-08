import { useEffect, useState, type FormEvent } from "react";
import {
  DesktopIpcError, desktopIpc, type StudioBundleAsset, type StudioBundleGetResult,
  type StudioBundleSummary, type StudioRun, type StudioWaveformPreview, type VlmFinetuneLaunchPayload,
} from "./desktopIpc";
import { useI18n } from "./i18n";

const MAX_THUMBNAIL_BYTES = 262_144;
const en = {
  title: "VQA & Audio Workbench",
  modality: "Bundle modality",
  all: "All modalities",
  text: "Text",
  vlm: "Vision (VQA)",
  audio_stt: "Speech to text",
  bundle: "Bundle",
  pickBundle: "Select a bundle",
  refresh: "Refresh bundles",
  noBundles: "No bundles in this view.",
  loading: "Loading…",
  listError: "Could not list bundles.",
  bundleError: "Could not load the selected bundle.",
  assetError: "Could not preview the selected asset.",
  heldOut: "Validation and test samples",
  noHeldOut: "No validation or test samples available to preview.",
  val: "Validation",
  test: "Test",
  prompt: "Prompt",
  reference: "Reference",
  asset: "Media asset",
  noMedia: "This bundle has no image or audio assets.",
  thumbnail: "Image preview",
  cap: "1 MiB IPC cap",
  truncated: "Thumbnail omitted. It exceeds the 256 KiB image preview limit.",
  ipcTruncated: "Thumbnail omitted. The bundle and image together exceed the IPC cap.",
  unsupportedImage: "This image format cannot be displayed as a thumbnail.",
  waveform: "Audio waveform",
  cursor: "Waveform cursor time",
  waveformUnavailable: "Waveform unavailable. Use a readable PCM WAV file for a waveform preview.",
  audioInfo: "Sample rate and channels",
  launchTitle: "Vision fine-tuning",
  baseModel: "Base model",
  modelRevision: "Model revision (optional, 40 lowercase hex characters)",
  allowUnsloth: "Allow Unsloth under the LGPL license",
  launch: "Launch VLM fine-tuning",
  launching: "Launching fine-tuning…",
  launched: "Run created",
  launchError: "Could not launch vision fine-tuning.",
};
type Copy = typeof en;
const vi: Copy = {
  title: "Hỏi đáp hình ảnh và âm thanh",
  modality: "Loại gói dữ liệu",
  all: "Tất cả các loại",
  text: "Văn bản",
  vlm: "Hỏi đáp hình ảnh (VQA)",
  audio_stt: "Chép lời từ âm thanh",
  bundle: "Gói dữ liệu",
  pickBundle: "Chọn gói dữ liệu",
  refresh: "Tải lại danh sách gói",
  noBundles: "Chưa có gói dữ liệu trong danh sách này.",
  loading: "Đang tải…",
  listError: "Không thể tải danh sách gói dữ liệu.",
  bundleError: "Không thể tải gói dữ liệu đã chọn.",
  assetError: "Không thể xem trước tệp đã chọn.",
  heldOut: "Mẫu kiểm định và kiểm thử",
  noHeldOut: "Chưa có mẫu kiểm định hoặc kiểm thử để xem trước.",
  val: "Kiểm định",
  test: "Kiểm thử",
  prompt: "Đề bài",
  reference: "Đáp án tham chiếu",
  asset: "Tệp hình ảnh hoặc âm thanh",
  noMedia: "Gói dữ liệu này chưa có tệp hình ảnh hoặc âm thanh.",
  thumbnail: "Ảnh xem trước",
  cap: "Giới hạn IPC 1 MiB",
  truncated: "Ảnh vượt giới hạn xem trước 256 KiB.",
  ipcTruncated: "Tổng dung lượng của gói dữ liệu và ảnh vượt giới hạn IPC.",
  unsupportedImage: "Định dạng ảnh này chưa hỗ trợ xem trước.",
  waveform: "Dạng sóng âm thanh",
  cursor: "Vị trí thời gian trên dạng sóng",
  waveformUnavailable: "Không thể hiển thị dạng sóng. Hãy dùng tệp WAV PCM có thể đọc được.",
  audioInfo: "Tần số lấy mẫu và số kênh",
  launchTitle: "Tinh chỉnh mô hình hình ảnh",
  baseModel: "Mô hình gốc",
  modelRevision: "Mã phiên bản mô hình (tùy chọn, 40 ký tự hex viết thường)",
  allowUnsloth: "Cho phép dùng Unsloth theo giấy phép LGPL",
  launch: "Bắt đầu tinh chỉnh VLM",
  launching: "Đang khởi tạo lượt tinh chỉnh…",
  launched: "Đã tạo lượt chạy",
  launchError: "Không thể khởi tạo lượt tinh chỉnh mô hình hình ảnh.",
};

type Props = {
  executionMode?: VlmFinetuneLaunchPayload["executionMode"];
  runtimeSpec?: string;
  launchDisabled?: boolean;
  onLaunch?: (run: StudioRun) => void;
};
type Load<T> = { data: T } | { error: unknown };
type Localized = { copy: Copy; language: "en" | "vi" };

function diagnosticCode(error: unknown) {
  return error instanceof DesktopIpcError ? ` (${error.diagnostic.code})` : "";
}

export function VqaAudioWorkbench({ startCollapsed = false, ...props }: Props & { startCollapsed?: boolean }) {
  const { language } = useI18n();
  const copy = language === "vi" ? vi : en;
  const [open, setOpen] = useState(!startCollapsed);
  return <details open={open} className="d5-panel" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary><strong role="heading" aria-level={2}>{copy.title}</strong></summary>
    {open && <BundleBrowser copy={copy} language={language} {...props} />}
  </details>;
}

function BundleBrowser({ copy, language, ...props }: Props & Localized) {
  const [modality, setModality] = useState<"all" | "vlm" | "audio_stt">("all");
  const [refresh, setRefresh] = useState(0);
  const [list, setList] = useState<Load<StudioBundleSummary[]>>();
  const [bundleId, setBundleId] = useState("");

  useEffect(() => {
    let current = true;
    setList(undefined);
    void desktopIpc.studioBundlesList(modality === "all" ? {} : { modality }).then(
      (result) => {
        if (!current) return;
        setList(Array.isArray(result?.bundles) ? { data: result.bundles } : { error: undefined });
      },
      (error: unknown) => { if (current) setList({ error }); },
    );
    return () => { current = false; };
  }, [modality, refresh]);

  const bundles = list && "data" in list ? list.data : [];
  const selected = bundles.find((bundle) => bundle.bundle_id === bundleId);
  return <>
    <div className="studio-form-grid">
      <label className="studio-field">{copy.modality}
        <select value={modality} onChange={(event) => {
          setBundleId("");
          setModality(event.currentTarget.value as typeof modality);
        }}>
          <option value="all">{copy.all}</option>
          <option value="vlm">{copy.vlm}</option>
          <option value="audio_stt">{copy.audio_stt}</option>
        </select>
      </label>
      <label className="studio-field">{copy.bundle}
        <select value={selected?.bundle_id ?? ""} disabled={!bundles.length}
          onChange={(event) => setBundleId(event.currentTarget.value)}>
          <option value="">{copy.pickBundle}</option>
          {bundles.map((bundle) => <option key={bundle.bundle_id} value={bundle.bundle_id}>
            {bundle.bundle_id} · {copy[bundle.modality]} · {bundle.sample_count.toLocaleString(language)}
          </option>)}
        </select>
      </label>
    </div>
    <div className="action-buttons">
      <button type="button" className="secondary-action" onClick={() => setRefresh((count) => count + 1)}>{copy.refresh}</button>
    </div>
    {!list && <p role="status">{copy.loading}</p>}
    {list && "error" in list && <p role="alert" className="action-error">{copy.listError}{diagnosticCode(list.error)}</p>}
    {list && "data" in list && !bundles.length && <p className="d5-empty">{copy.noBundles}</p>}
    {selected && <BundleInspector key={selected.bundle_id} bundleId={selected.bundle_id} copy={copy} language={language} {...props} />}
  </>;
}

function BundleInspector({ bundleId, copy, language, ...props }: Props & Localized & { bundleId: string }) {
  const [result, setResult] = useState<Load<StudioBundleGetResult>>();
  const [assetPath, setAssetPath] = useState("");
  useEffect(() => {
    let current = true;
    void desktopIpc.studioBundlesGet({ bundleId, includeHeldOutSamples: true }).then(
      (data) => { if (current) setResult({ data }); },
      (error: unknown) => { if (current) setResult({ error }); },
    );
    return () => { current = false; };
  }, [bundleId]);

  if (!result) return <p role="status">{copy.loading}</p>;
  if ("error" in result) return <p role="alert" className="action-error">{copy.bundleError}{diagnosticCode(result.error)}</p>;
  const { bundle, held_out_samples: heldOut = [] } = result.data;
  const assets = bundle.assets.filter(({ media_type }) => media_type.startsWith("image/") || media_type.startsWith("audio/"));
  const asset = assets.find((entry) => entry.rel_path === assetPath) ?? assets[0];
  return <div className="studio-stack">
    {asset ? <>
      <label className="studio-field">{copy.asset}
        <select value={asset.rel_path} onChange={(event) => setAssetPath(event.currentTarget.value)}>
          {assets.map((entry) => <option key={entry.rel_path} value={entry.rel_path}>{entry.rel_path}</option>)}
        </select>
      </label>
      <AssetInspector key={asset.asset_digest} bundleId={bundleId} asset={asset} copy={copy} language={language} />
    </> : <p className="d5-empty">{copy.noMedia}</p>}
    <section className="eval-card">
      <h3>{copy.heldOut}</h3>
      {!heldOut.length && <p className="d5-empty">{copy.noHeldOut}</p>}
      {heldOut.map((sample) => <details key={sample.sample_id} className="studio-telemetry-details">
        <summary>{copy[sample.split]} · {sample.sample_id}</summary>
        <dl>
          <dt>{copy.prompt}</dt><dd><pre className="eval-pre">{sample.prompt || "—"}</pre></dd>
          <dt>{copy.reference}</dt><dd><pre className="eval-pre">{sample.reference || "—"}</pre></dd>
        </dl>
        <div className="action-buttons">{sample.asset_refs.map((ref) => <button key={ref.rel_path}
          type="button" className="secondary-action" onClick={() => setAssetPath(ref.rel_path)}>{ref.rel_path}</button>)}</div>
      </details>)}
    </section>
    {bundle.modality === "vlm" && <VlmLaunchForm bundleId={bundleId} copy={copy} {...props} />}
  </div>;
}

function AssetInspector({ bundleId, asset, copy, language }: Localized & { bundleId: string; asset: StudioBundleAsset }) {
  const [result, setResult] = useState<Load<StudioBundleGetResult>>();
  const { asset_digest: digest, media_type: mediaType } = asset;
  const isAudio = mediaType.startsWith("audio/");
  useEffect(() => {
    let current = true;
    void desktopIpc.studioBundlesGet({
      bundleId, previewAssetDigest: digest, previewMaxBytes: isAudio ? 1 : MAX_THUMBNAIL_BYTES,
      ...(isAudio ? { includeWaveform: true } : {}),
    }).then(
      (data) => { if (current) setResult({ data }); },
      (error: unknown) => { if (current) setResult({ error }); },
    );
    return () => { current = false; };
  }, [bundleId, digest, isAudio]);

  if (!result) return <p role="status">{copy.loading}</p>;
  if ("error" in result) return <p role="alert" className="action-error">{copy.assetError}{diagnosticCode(result.error)}</p>;
  const { waveform_preview: waveform, asset_preview: image } = result.data;
  if (isAudio) return <section className="eval-card">
    <h3>{copy.waveform}</h3>
    {waveform?.available ? <AudioWaveform waveform={waveform} copy={copy} language={language} /> :
      <p className="wvi-notice">{copy.waveformUnavailable}</p>}
  </section>;
  return <section className="eval-card">
    <div className="studio-run-head"><h3>{copy.thumbnail}</h3><span className="d5-state">{copy.cap}</span></div>
    {image?.truncated ? <p role="status" className="wvi-notice">
      {image.truncation_reason === "ipc_limit" ? copy.ipcTruncated : copy.truncated}
    </p>
      : image?.data_uri ? <img src={image.data_uri} width={Math.min(image.metadata.width ?? 256, 256)}
        alt={`${copy.thumbnail} · ${asset.rel_path}`} />
      : <p className="wvi-notice">{copy.unsupportedImage}</p>}
  </section>;
}

function AudioWaveform({ waveform, copy, language }: Localized & {
  waveform: Extract<StudioWaveformPreview, { available: true }>;
}) {
  const [cursor, setCursor] = useState(0);
  const { peaks, duration_ms, sample_rate, channels } = waveform;
  const width = 400;
  const height = 72;
  const mid = height / 2;
  const path = peaks.map((peak, index) => {
    const x = (index + 0.5) * width / peaks.length;
    return `M${x},${mid - peak * mid}V${mid + peak * mid}`;
  }).join(" ");
  const cursorX = width * cursor / duration_ms;
  const elapsed = (cursor / 1000).toLocaleString(language, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const duration = (duration_ms / 1000).toLocaleString(language, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return <>
    <svg role="img" aria-label={copy.waveform} viewBox={`0 0 ${width} ${height}`} width="100%"
      preserveAspectRatio="none" onPointerMove={(event) => {
        const bounds = event.currentTarget.getBoundingClientRect();
        if (bounds.width > 0) {
          setCursor(duration_ms * Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width)));
        }
      }}>
      <path d={`M0,${mid}H${width}`} stroke="currentColor" opacity={0.25} />
      <path d={path} stroke="currentColor" fill="none" />
      <line x1={cursorX} x2={cursorX} y1={0} y2={height} stroke="var(--accent, currentColor)" strokeWidth={2} />
    </svg>
    <label className="studio-field">{copy.cursor}
      <input type="range" min={0} max={duration_ms} step="any" value={cursor}
        aria-valuetext={`${elapsed} s`} onChange={(event) => setCursor(event.currentTarget.valueAsNumber)} />
    </label>
    <output aria-label={copy.cursor}>{elapsed} s / {duration} s</output>
    <p className="d5-subcopy">{copy.audioInfo} · {sample_rate.toLocaleString(language)} Hz · {channels}</p>
  </>;
}

function VlmLaunchForm({ bundleId, copy, executionMode = "notebook_fallback", runtimeSpec, launchDisabled, onLaunch }: Props & {
  bundleId: string; copy: Copy;
}) {
  const [baseModel, setBaseModel] = useState("Qwen/Qwen2.5-VL-3B-Instruct");
  const [modelRevision, setModelRevision] = useState("");
  const [allowUnslothLgpl, setAllowUnslothLgpl] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [result, setResult] = useState<Load<StudioRun>>();
  const disabled = launchDisabled || launching;

  async function launch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (disabled || !baseModel.trim() || (modelRevision && !/^[a-f0-9]{40}$/.test(modelRevision))) return;
    setLaunching(true);
    setResult(undefined);
    try {
      const { run } = await desktopIpc.studioVlmFinetuneLaunch({
        bundleId, baseModel: baseModel.trim(), allowUnslothLgpl, executionMode,
        ...(runtimeSpec ? { runtimeSpec } : {}),
        ...(modelRevision ? { modelRevision } : {}),
      });
      setResult({ data: run });
      onLaunch?.(run);
    } catch (error) {
      setResult({ error });
    } finally {
      setLaunching(false);
    }
  }

  return <form className="eval-card" onSubmit={(event) => void launch(event)}>
    <h3>{copy.launchTitle}</h3>
    <div className="studio-form-grid">
      <label className="studio-field">{copy.baseModel}
        <input value={baseModel} required disabled={disabled} onChange={(event) => setBaseModel(event.currentTarget.value)} />
      </label>
      <label className="studio-field">{copy.modelRevision}
        <input value={modelRevision} maxLength={40} pattern="[a-f0-9]{40}" disabled={disabled}
          onChange={(event) => setModelRevision(event.currentTarget.value)} />
      </label>
      <label className="studio-checkbox">
        <input type="checkbox" checked={allowUnslothLgpl} disabled={disabled}
          onChange={(event) => setAllowUnslothLgpl(event.currentTarget.checked)} />{copy.allowUnsloth}
      </label>
    </div>
    <div className="action-buttons">
      <button className="primary-action" type="submit" disabled={disabled || !baseModel.trim()}>
        {launching ? copy.launching : copy.launch}
      </button>
    </div>
    {result && ("data" in result
      ? <p role="status">{copy.launched} · {result.data.run_id}</p>
      : <p role="alert" className="action-error">{copy.launchError}{diagnosticCode(result.error)}</p>)}
  </form>;
}
