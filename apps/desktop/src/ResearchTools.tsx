import { useState } from "react";
import { desktopIpc } from "./desktopIpc";
import { useI18n } from "./i18n";

type Fields = Record<string, string>;
type Catalog = { operations: Record<string, Fields>; requires_review: Record<string, Fields>; models: Fields };

const labels: Record<string, [string, string]> = {
  "paper-list": ["Các bài báo trong dự án", "List project papers"],
  "paper-get": ["Xem chi tiết bài báo", "Inspect paper"],
  "paper-extract": ["Trích xuất phương pháp", "Extract method"],
  "paper-run": ["Chạy cách ly", "Run in isolation"],
  "paper-approve": ["Duyệt phương pháp", "Approve method"],
  "paper-reproduction": ["Ghi kết quả tái lập", "Record reproduction"],
  "paper-benefit": ["Ghi tác động đến dự án", "Record project impact"],
  "paper-cancel": ["Hủy thử nghiệm bài báo", "Cancel paper run"],
  "batch-held-out": ["Khóa tập đánh giá", "Pin evaluation rows"],
  "batch-measure": ["Chấm các nhánh trên cùng tập đánh giá", "Score branch predictions on the same samples"],
  "batch-plan": ["Lập kế hoạch nhiều bài", "Plan paper batch"],
  "batch-approve": ["Duyệt kế hoạch", "Approve batch"],
  "batch-status": ["Theo dõi tiến độ", "Check batch status"],
  "batch-run": ["Chạy gói đã duyệt", "Run approved bundle"],
  "batch-compare": ["So sánh kết quả", "Compare results"],
  "batch-cancel": ["Hủy đợt chạy", "Cancel batch"],
  "conflict-list": ["Xem xung đột", "Inspect conflicts"],
  "conflict-halt": ["A · Giải thích và dừng", "A · Explain and halt"],
  "conflict-adapt": ["B · Điều chỉnh phương pháp", "B · Adapt method"],
  "conflict-explore": ["C · Đề xuất giả thuyết mới", "C · Explore a hypothesis"],
  "experiment-list": ["Danh sách thử nghiệm", "List experiments"],
  "experiment-get": ["Xem thử nghiệm", "Inspect experiment"],
  "experiment-propose": ["Đề xuất thử nghiệm", "Propose experiment"],
  "experiment-from-conflict": ["Thử nghiệm từ xung đột", "Experiment from conflict"],
  "experiment-approve": ["Duyệt thử nghiệm", "Approve experiment"],
  "experiment-evaluate": ["Ghi đánh giá thử nghiệm", "Record evaluation"],
  "sources-list": ["Xem nguồn đề xuất", "List proposed sources"],
  "sources-search": ["Tìm trong dự án", "Search project sources"],
  "sources-online": ["Tìm trên Crossref", "Search Crossref"],
  "source-view": ["Xem nguồn", "Inspect source"],
  "source-add": ["Thêm vào phân tích", "Add to analysis"],
  "source-dismiss": ["Bỏ qua nguồn", "Dismiss source"],
  "lean-verify": ["Kiểm chứng bằng Lean 4", "Verify with Lean 4"],
};

export function ResearchTools({ project }: { project: string }) {
  const vi = useI18n().language === "vi";
  const [catalog, setCatalog] = useState<Catalog>();
  const [operation, setOperation] = useState("paper-list");
  const [text, setText] = useState("{}");
  const [busy, setBusy] = useState(false);
  const [output, setOutput] = useState("");
  const [summary, setSummary] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [query, setQuery] = useState("");
  const review = catalog?.requires_review[operation] !== undefined;
  const fields = operation === "models" ? catalog?.models :
    catalog?.operations[operation] ?? catalog?.requires_review[operation];

  async function request(load: boolean) {
    if (busy || (!load && review && !confirmed)) return;
    setBusy(true);
    setOutput(""); setSummary("");
    try {
      const inputs = load ? {} : JSON.parse(text);
      const result = await desktopIpc.researchMap(project, {
        action: !load && review ? "research_review" : "research_tool",
        payload: { operation: load ? "catalog" : operation, inputs },
      });
      if (load) setCatalog(result as Catalog);
      else {
        if (operation === "models") {
          const { recommended_count, total_candidates, tested_count } =
            (result as {conclusion_scope: Record<string, number>}).conclusion_scope;
          setSummary(vi
            ? `Đề xuất ${recommended_count}/${total_candidates} mô hình · Đã thử nghiệm ${tested_count}`
            : `Recommended ${recommended_count}/${total_candidates} models · Tested ${tested_count}`);
        }
        if (operation === "batch-measure" || operation === "batch-compare") {
          const { arms, verification_scope } = result as {
            arms: { bundle_id: string; status: string; paired_measurement: boolean; score: number | null }[];
            verification_scope: { verdict: string };
          };
          setSummary([verification_scope.verdict, ...arms.map(arm => {
            const score = arm.status !== "completed" ? arm.status : arm.paired_measurement && arm.score !== null
              ? arm.score.toFixed(3) : (vi ? "chưa đo đối chứng" : "unpaired");
            return `${arm.bundle_id} · ${score}`;
          })].join(" / "));
        }
        setOutput(JSON.stringify(result, null, 2));
      }
    } catch (error) {
      setOutput(error instanceof Error ? error.message : String(error));
    } finally {
      setConfirmed(false);
      setBusy(false);
    }
  }

  async function searchModels() {
    setBusy(true);
    setOutput(""); setSummary("");
    try {
      const { results } = await desktopIpc.studioHfSearch({ query: query.trim(), kind: "model", limit: 8 });
      const candidates = results.map(({ repo_id, sha, license, gated, total_safetensors_bytes }) =>
        ({ repo_id, revision: sha, license, gated, size_bytes: total_safetensors_bytes || null,
          checked_at: new Date().toISOString() }));
      setText(JSON.stringify({ candidates }, null, 2));
    } catch (error) {
      setOutput(String(error));
    } finally { setBusy(false); }
  }

  return <details className="research-tools" onToggle={e => {
    if (e.currentTarget.open && !catalog) void request(true);
  }}>
    <summary>{vi ? "Công cụ nghiên cứu nâng cao" : "Advanced research tools"}</summary>
    {catalog && <fieldset disabled={busy}>
      <label>{vi ? "Tác vụ" : "Operation"}
        <select value={operation} onChange={e => {
          const key = e.target.value;
          setOperation(key);
          setConfirmed(false);
          setOutput(""); setSummary("");
          const spec = catalog.operations[key] ?? catalog.requires_review[key] ?? catalog.models;
          setText(JSON.stringify(Object.fromEntries(Object.entries(spec)
            .filter(([, v]) => v === "required").map(([k]) => [k, ["candidates", "public_keywords", "held_out"].includes(k) ? [] : null])), null, 2));
        }}>
          <option value="models">{vi ? "So sánh mô hình" : "Compare models"}</option>
          {Object.keys(catalog.operations).map(key => <option key={key} value={key}>{labels[key]?.[vi ? 0 : 1] ?? key}</option>)}
          <optgroup label={vi ? "Người dùng duyệt" : "Human review"}>
            {Object.keys(catalog.requires_review).map(key => <option key={key} value={key}>{labels[key]?.[vi ? 0 : 1] ?? key}</option>)}
          </optgroup>
        </select>
      </label>
      {operation === "models" && <div>
        <small>{vi ? "Tra cứu trực tuyến, sau đó so sánh tại máy theo thông tin công bố." : "Search online, then compare published metadata locally."}</small>
        <input placeholder="Hugging Face" aria-label="Hugging Face" value={query} onChange={e => setQuery(e.target.value)} />
        <button type="button" disabled={!query.trim()} onClick={searchModels}>
          {vi ? "Tìm trên Hugging Face" : "Search Hugging Face"}</button>
      </div>}
      {operation === "batch-measure" && <small>{vi
        ? "Mỗi nhánh đã chạy cần tệp predictions.json trong mốc đã lưu. Điểm khớp chính xác chỉ phản ánh các mẫu này."
        : "Each completed branch needs predictions.json in its saved checkpoint. Exact-match scores apply only to these samples."}</small>}
      {operation === "sources-online" && <p>{vi
        ? "Chỉ nhập từ khóa công khai vào public_keywords. Khi duyệt, các từ này sẽ được gửi đến Crossref."
        : "Only enter public terms in public_keywords. Approval sends those terms to Crossref."}</p>}
      <label>{vi ? "Tham số JSON" : "JSON inputs"}
        <textarea rows={6} value={text} onChange={e => { setText(e.target.value); setConfirmed(false); setOutput(""); setSummary(""); }} />
      </label>
      <small>{Object.keys(fields ?? {}).join(" · ")}</small>
      {review && <label><input type="checkbox" checked={confirmed}
        onChange={e => setConfirmed(e.target.checked)} />
        {vi ? "Tôi đã xem và duyệt tác vụ cùng các tham số trên" : "I reviewed and approve this operation and its inputs"}
      </label>}
      <button type="button" disabled={review && !confirmed} onClick={() => void request(false)}>
        {vi ? "Thực hiện tác vụ" : "Run operation"}</button>
    </fieldset>}
    {busy && <p role="status">…</p>}
    {summary && <strong>{summary}</strong>}
    {output && <pre role="status">{output}</pre>}
  </details>;
}
