import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type WheelEvent as ReactWheelEvent } from "react";
import type { ForkMilestone } from "./ForkHistoryDrawer";
import { clampForkZoom, FORK_ZOOM_MAX, FORK_ZOOM_MIN, FORK_ZOOM_STEP } from "./forkCompare";
import { getForkHistoryCopy, type ForkHistoryLocale } from "./forkHistoryCopy";
import "./ForkTree.css";

const stepX = 202, stepY = 106, width = 164, height = 78;

type Point = { item: ForkMilestone; x: number; y: number; parent?: Point };

function layout(items: ForkMilestone[]) {
  const ids = new Set(items.map(m => m.checkpoint_id));
  const children = new Map<string, ForkMilestone[]>();
  const roots: ForkMilestone[] = [];
  for (const item of items) {
    const parent = item.parent_checkpoint_id ?? item.forked_from_checkpoint_id;
    if (!parent || !ids.has(parent)) roots.push(item);
    else {
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent)!.push(item);
    }
  }
  const points = new Map<string, Point>();
  let row = 0;
  // Iterative traversal keeps long histories safe. Break cycles at the first unvisited node.
  for (const root of [...roots, ...items]) {
    if (points.has(root.checkpoint_id)) continue;
    const stack: {item: ForkMilestone; parent?: Point}[] = [{item: root}];
    while (stack.length) {
      const {item, parent} = stack.pop()!;
      if (points.has(item.checkpoint_id)) continue;
      const point = {item, parent, x: parent ? parent.x + stepX : 18, y: row * stepY + 18};
      points.set(item.checkpoint_id, point);
      const next = children.get(item.checkpoint_id) ?? [];
      next.sort((a, b) => Number(a.branch_name === item.branch_name) - Number(b.branch_name === item.branch_name));
      for (const child of next) stack.push({item: child, parent: point});
      if (!next.length) row++;
    }
    if (row === Math.floor(points.get(root.checkpoint_id)!.y / stepY)) row++;
  }
  return points;
}

export function ForkTree({
  items,
  selected,
  locale,
  onSelect,
  fullscreen = false,
  compareMode = false,
  compareIds,
}: {
  items: ForkMilestone[];
  selected?: string;
  locale: ForkHistoryLocale;
  onSelect: (item: ForkMilestone) => void;
  fullscreen?: boolean;
  compareMode?: boolean;
  compareIds?: [string | null, string | null];
}) {
  const copy = getForkHistoryCopy(locale);
  const points = layout(items);
  const compareA = compareMode ? (compareIds?.[0] ?? null) : null;
  const compareB = compareMode ? (compareIds?.[1] ?? null) : null;

  const activeA = new Set<string>();
  const activeB = new Set<string>();
  const primaryId = compareA ?? selected ?? "";
  for (let p = points.get(primaryId); p; p = p.parent) activeA.add(p.item.checkpoint_id);
  if (compareB) {
    for (let p = points.get(compareB); p; p = p.parent) activeB.add(p.item.checkpoint_id);
  }

  const nodes = Array.from(points.values());
  const canvasWidth = nodes.reduce((max, p) => Math.max(max, p.x + width + 18), 0);
  const canvasHeight = nodes.reduce((max, p) => Math.max(max, p.y + height + 18), 0);

  const viewport = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [panning, setPanning] = useState(false);
  const panState = useRef<{ pointerId: number; startX: number; startY: number; scrollLeft: number; scrollTop: number } | null>(null);

  useEffect(() => {
    const box = viewport.current;
    const node = box?.querySelector<HTMLButtonElement>('[aria-pressed="true"]');
    if (box && node && !compareMode) {
      box.scrollLeft = node.offsetLeft * zoom - (box.clientWidth - width * zoom) / 2;
      box.scrollTop = node.offsetTop * zoom - (box.clientHeight - height * zoom) / 2;
    }
  }, [selected, items, compareMode, zoom]);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== undefined && event.button !== 0) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest("button")) return;
    const box = viewport.current;
    if (!box) return;
    const pointerId = typeof event.pointerId === "number" ? event.pointerId : 0;
    panState.current = {
      pointerId,
      startX: event.clientX,
      startY: event.clientY,
      scrollLeft: box.scrollLeft,
      scrollTop: box.scrollTop,
    };
    setPanning(true);
    event.currentTarget.setPointerCapture?.(pointerId);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = panState.current;
    const box = viewport.current;
    const pointerId = typeof event.pointerId === "number" ? event.pointerId : 0;
    if (!state || !box || state.pointerId !== pointerId) return;
    const dx = event.clientX - state.startX;
    const dy = event.clientY - state.startY;
    box.scrollLeft = state.scrollLeft - dx;
    box.scrollTop = state.scrollTop - dy;
  };

  const stopPan = (event: ReactPointerEvent<HTMLDivElement>) => {
    const pointerId = typeof event.pointerId === "number" ? event.pointerId : 0;
    if (panState.current && panState.current.pointerId === pointerId) {
      panState.current = null;
      setPanning(false);
      if (event.currentTarget.hasPointerCapture?.(pointerId)) {
        event.currentTarget.releasePointerCapture(pointerId);
      }
    }
  };

  const handleWheel = (event: ReactWheelEvent<HTMLDivElement>) => {
    if (!(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    const delta = event.deltaY < 0 ? FORK_ZOOM_STEP : -FORK_ZOOM_STEP;
    setZoom((prev) => clampForkZoom(prev + delta));
  };

  const zoomPercent = `${Math.round(zoom * 100)}%`;

  return (
    <div className={`fork-tree-shell${fullscreen ? " is-fullscreen" : ""}`}>
      <div className="fork-key">
        <div className="fork-key-meta">
          <strong>{locale === "vi" ? "Sơ đồ nhánh" : "Branch map"}</strong>
          <span>{copy.panHint}</span>
        </div>
        <div className="fork-zoom-controls" role="group" aria-label={copy.zoomResetLabel}>
          <button
            type="button"
            className="secondary-action fork-zoom-btn"
            data-testid="fork-zoom-out"
            aria-label={copy.zoomOutLabel}
            disabled={zoom <= FORK_ZOOM_MIN}
            onClick={() => setZoom((prev) => clampForkZoom(prev - FORK_ZOOM_STEP))}
          >
            −
          </button>
          <span className="fork-zoom-level" data-testid="fork-zoom-level" aria-live="polite">
            {zoomPercent}
          </span>
          <button
            type="button"
            className="secondary-action fork-zoom-btn"
            data-testid="fork-zoom-in"
            aria-label={copy.zoomInLabel}
            disabled={zoom >= FORK_ZOOM_MAX}
            onClick={() => setZoom((prev) => clampForkZoom(prev + FORK_ZOOM_STEP))}
          >
            +
          </button>
          <button
            type="button"
            className="secondary-action fork-zoom-reset"
            data-testid="fork-zoom-reset"
            aria-label={copy.zoomResetLabel}
            onClick={() => setZoom(1)}
          >
            {copy.zoomResetLabel}
          </button>
        </div>
      </div>
      <div
        className={`fork-map${fullscreen ? " is-fullscreen" : ""}`}
        ref={viewport}
        data-testid="fork-milestone-list"
        data-panning={panning ? "true" : "false"}
        data-zoom={String(zoom)}
        role="group"
        aria-label={copy.drawerTitle}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={stopPan}
        onPointerCancel={stopPan}
        onWheel={handleWheel}
      >
        {!items.length && <p>{copy.emptyState}</p>}
        {!!items.length && (
          <div
            className="fork-canvas-stage"
            style={{
              width: Math.ceil(canvasWidth * zoom),
              height: Math.ceil(canvasHeight * zoom),
            }}
          >
            <div
              className="fork-canvas"
              style={{
                width: canvasWidth,
                height: canvasHeight,
                transform: `scale(${zoom})`,
                transformOrigin: "0 0",
              }}
            >
              <svg aria-hidden="true" width="100%" height="100%">
                {nodes.map(({item, x, y, parent}) => {
                  if (!parent) return null;
                  const start = parent.x + width, top = parent.y + height / 2;
                  const mid = (start + x) / 2;
                  const edgeClass = activeB.has(item.checkpoint_id) && !activeA.has(item.checkpoint_id)
                    ? "compare-b"
                    : activeA.has(item.checkpoint_id)
                      ? "traced"
                      : "";
                  return <path key={item.checkpoint_id} className={edgeClass}
                    d={top === y + height / 2 ? `M${start} ${top}H${x}` :
                      `M${start} ${top}H${mid-9}q9 0 9 9V${y + height/2-9}q0 9 9 9H${x}`} />;
                })}
              </svg>
              {nodes.map(({item, x, y, parent}) => {
                const isSlotA = compareA === item.checkpoint_id;
                const isSlotB = compareB === item.checkpoint_id;
                const compareSlot = isSlotA ? "A" : isSlotB ? "B" : undefined;
                const nodeClasses = [
                  activeA.has(item.checkpoint_id) ? "traced" : "",
                  activeB.has(item.checkpoint_id) ? "compare-b" : "",
                  isSlotA ? "is-compare-a" : "",
                  isSlotB ? "is-compare-b" : "",
                ].filter(Boolean).join(" ");
                return (
                  <button
                    key={item.checkpoint_id}
                    type="button"
                    aria-pressed={selected === item.checkpoint_id || isSlotA || isSlotB}
                    data-compare-slot={compareSlot}
                    className={nodeClasses}
                    style={{left: x, top: y, width, height}}
                    title={`${item.name} · ${item.branch_name} · ${item.source_label}`}
                    aria-description={parent ? `${copy.parentLabel} · ${parent.item.name}` : item.source_label}
                    onClick={() => onSelect(item)}
                  >
                    {compareSlot && (
                      <em className={`fork-compare-pill slot-${compareSlot.toLowerCase()}`}>{compareSlot}</em>
                    )}
                    <span>{item.is_draft ? copy.draftBadge : item.branch_name}</span>
                    <strong>{item.is_draft ? item.name.replace(/^exp\/from-/, "") : item.name}</strong>
                    <small className={item.is_serving ? "live" : ""}>{item.is_serving ? "● " + copy.servingBadge
                      : item.is_draft ? item.branch_name : item.eval_summary || item.created_at.slice(0, 10)}</small>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
