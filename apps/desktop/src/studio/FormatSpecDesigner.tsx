import React, { useMemo, useState } from 'react';

export interface FormatSpecRule {
  glob: string;
  group: number;
  codec: 'raw' | 'zlib';
}

export interface FormatSpecV1 {
  schema_version: 1;
  id: string;
  version: string;
  container: 'indexed_v1';
  magic_hex: string;
  alignment: number;
  block_bytes: number;
  default_codec: 'raw' | 'zlib';
  rules: FormatSpecRule[];
}

const SAMPLE_SPECS: Record<string, FormatSpecV1> = {
  'builtin.indexed_default@1.0.0': {
    schema_version: 1,
    id: 'builtin.indexed_default',
    version: '1.0.0',
    container: 'indexed_v1',
    magic_hex: '4446494458563031',
    alignment: 4096,
    block_bytes: 4194304,
    default_codec: 'raw',
    rules: [],
  },
  'builtin.moe_cold@1.0.0': {
    schema_version: 1,
    id: 'builtin.moe_cold',
    version: '1.0.0',
    container: 'indexed_v1',
    magic_hex: '4d4f45434f4c4431',
    alignment: 4096,
    block_bytes: 4194304,
    default_codec: 'raw',
    rules: [
      { glob: '*.router.weight', group: 0, codec: 'raw' },
      { glob: '*.experts.*', group: 2, codec: 'zlib' },
    ],
  },
};

function validateSpecClient(rawJson: string): {
  valid: boolean;
  spec?: FormatSpecV1;
  error?: string;
} {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch (err) {
    return { valid: false, error: err instanceof Error ? err.message : 'Invalid JSON' };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { valid: false, error: 'SPEC_INVALID $: JSON object required' };
  }
  const obj = parsed as Record<string, unknown>;
  const required = [
    'schema_version',
    'id',
    'version',
    'container',
    'magic_hex',
    'alignment',
    'block_bytes',
    'default_codec',
    'rules',
  ];
  for (const key of required) {
    if (!(key in obj)) {
      return { valid: false, error: `SPEC_INVALID $.${key}: required field` };
    }
  }
  if (obj.schema_version !== 1) {
    return { valid: false, error: 'SPEC_INVALID $.schema_version: must be 1' };
  }
  if (obj.container !== 'indexed_v1') {
    return { valid: false, error: 'SPEC_INVALID $.container: expected indexed_v1' };
  }
  if (typeof obj.magic_hex !== 'string' || !/^[0-9a-fA-F]{16}$/.test(obj.magic_hex)) {
    return { valid: false, error: 'SPEC_INVALID $.magic_hex: must be 16 hex chars (8 bytes)' };
  }
  const align = obj.alignment;
  if (typeof align !== 'number' || !Number.isInteger(align) || align < 1 || (align & (align - 1)) !== 0) {
    return { valid: false, error: 'SPEC_INVALID $.alignment: power of two integer required' };
  }
  if (obj.default_codec !== 'raw' && obj.default_codec !== 'zlib') {
    return { valid: false, error: 'SPEC_INVALID $.default_codec: raw or zlib required' };
  }
  if (!Array.isArray(obj.rules)) {
    return { valid: false, error: 'SPEC_INVALID $.rules: array required' };
  }
  const seen = new Set<string>();
  for (let i = 0; i < obj.rules.length; i += 1) {
    const r = obj.rules[i] as Record<string, unknown>;
    if (!r || typeof r.glob !== 'string' || !r.glob.trim()) {
      return { valid: false, error: `SPEC_INVALID $.rules[${i}].glob: non-empty pattern required` };
    }
    if (seen.has(r.glob)) {
      return { valid: false, error: `SPEC_INVALID $.rules[${i}].glob: duplicate pattern` };
    }
    seen.add(r.glob);
    if (r.codec !== 'raw' && r.codec !== 'zlib') {
      return { valid: false, error: `SPEC_INVALID $.rules[${i}].codec: raw or zlib required` };
    }
  }
  return { valid: true, spec: obj as unknown as FormatSpecV1 };
}

export interface FormatSpecDesignerProps {
  lang?: 'vi' | 'en';
  sourcePath?: string;
}

const s = {
  card: {
    marginTop: 12,
    borderRadius: 10,
    borderWidth: 1,
    borderStyle: 'solid' as const,
    borderColor: 'var(--line)',
    backgroundColor: 'var(--surface-elevated)',
    padding: 12,
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    cursor: 'pointer',
  },
  title: {
    fontSize: 13,
    fontWeight: 600,
    color: 'var(--text-primary)',
  },
  body: {
    marginTop: 10,
    display: 'flex',
    flexDirection: 'column' as const,
    gap: 10,
  },
  row: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    flexWrap: 'wrap' as const,
  },
  select: {
    height: 30,
    padding: '0 8px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid' as const,
    borderColor: 'var(--line)',
    backgroundColor: 'var(--surface)',
    color: 'var(--text-primary)',
    fontSize: 12,
  },
  button: {
    height: 30,
    padding: '0 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid' as const,
    borderColor: 'var(--line)',
    backgroundColor: 'var(--surface-subtle)',
    color: 'var(--text-primary)',
    fontSize: 12,
    fontWeight: 500,
    cursor: 'pointer',
  },
  primaryBtn: {
    backgroundColor: 'var(--primary-bg)',
    borderColor: 'var(--primary-bg)',
    color: 'var(--primary-fg, #ffffff)',
  },
  textarea: {
    width: '100%',
    minHeight: 150,
    padding: 8,
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid' as const,
    borderColor: 'var(--line)',
    backgroundColor: 'var(--surface)',
    color: 'var(--text-primary)',
    fontFamily: 'var(--font-mono)',
    fontSize: 12,
    boxSizing: 'border-box' as const,
    resize: 'vertical' as const,
  },
  byteBar: {
    display: 'flex',
    gap: 4,
    flexWrap: 'wrap' as const,
  },
  segment: {
    padding: '4px 8px',
    borderRadius: 5,
    borderWidth: 1,
    borderStyle: 'solid' as const,
    borderColor: 'var(--line)',
    backgroundColor: 'var(--surface)',
    color: 'var(--text-primary)',
    fontFamily: 'var(--font-mono)',
    fontSize: 11,
  },
  okBanner: {
    padding: '6px 8px',
    borderRadius: 6,
    backgroundColor: 'var(--diff-ins-bg)',
    color: 'var(--diff-ins-fg)',
    fontSize: 12,
    fontFamily: 'var(--font-mono)',
  },
  errBanner: {
    padding: '6px 8px',
    borderRadius: 6,
    backgroundColor: 'var(--diff-del-bg)',
    color: 'var(--diff-del-fg)',
    fontSize: 12,
    fontFamily: 'var(--font-mono)',
  },
};

export const FormatSpecDesigner: React.FC<FormatSpecDesignerProps> = ({ lang = 'vi' }) => {
  const [open, setOpen] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string>('builtin.moe_cold@1.0.0');
  const [rawJson, setRawJson] = useState<string>(() =>
    JSON.stringify(SAMPLE_SPECS['builtin.moe_cold@1.0.0'], null, 2)
  );
  const [savedAt, setSavedAt] = useState<string | null>(null);

  const check = useMemo(() => validateSpecClient(rawJson), [rawJson]);

  const storageKey = check.spec ? `dataforge.format_spec.${check.spec.id}@${check.spec.version}` : null;

  const handleLoadSample = (key: string) => {
    setSelectedKey(key);
    const spec = SAMPLE_SPECS[key];
    if (spec) {
      setRawJson(JSON.stringify(spec, null, 2));
      setSavedAt(null);
    }
  };

  const handleSaveLocal = () => {
    if (!check.valid || !storageKey) return;
    try {
      window.localStorage.setItem(storageKey, rawJson);
      setSavedAt(storageKey);
    } catch {
      // Ignore storage quota errors in restricted webviews
    }
  };

  const layoutSegments = useMemo(() => {
    if (!check.spec) return [];
    const grouped = new Map<number, FormatSpecRule[]>();
    for (const r of check.spec.rules) {
      const list = grouped.get(r.group) ?? [];
      list.push(r);
      grouped.set(r.group, list);
    }
    const items: string[] = [`MAGIC 8B (${check.spec.magic_hex.slice(0, 8)})`];
    const groups = Array.from(grouped.keys()).sort((a, b) => a - b);
    for (const g of groups) {
      const rules = grouped.get(g) ?? [];
      items.push(`G${g}: ${rules.map((r) => `${r.glob}[${r.codec}]`).join(', ')}`);
    }
    if (!grouped.has(1)) {
      items.push(`G1: default[${check.spec.default_codec}]`);
    }
    items.push(`ALIGN ${check.spec.alignment}B`);
    items.push('INDEX JSON');
    items.push('FOOTER DFIDX001');
    return items;
  }, [check.spec]);

  return (
    <div style={s.card} data-testid="format-spec-designer">
      <div
        style={s.header}
        role="button"
        tabIndex={0}
        onClick={() => setOpen((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            setOpen((v) => !v);
          }
        }}
      >
        <span style={s.title}>
          {lang === 'vi' ? 'Trình thiết kế định dạng (Format SDK v1)' : 'Format Spec Designer (SDK v1)'}
        </span>
        <span style={s.segment}>{open ? '−' : '+'}</span>
      </div>

      {open && (
        <div style={s.body}>
          <div style={s.row}>
            <select
              aria-label={lang === 'vi' ? 'Mẫu định dạng' : 'Format template'}
              value={selectedKey}
              onChange={(e) => handleLoadSample(e.target.value)}
              style={s.select}
            >
              {Object.keys(SAMPLE_SPECS).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={handleSaveLocal}
              disabled={!check.valid}
              style={{
                ...s.button,
                ...(check.valid ? s.primaryBtn : { opacity: 0.55, cursor: 'not-allowed' }),
              }}
            >
              {lang === 'vi' ? 'Lưu đặc tả' : 'Save Spec'}
            </button>
            {savedAt && <span style={s.segment}>{savedAt}</span>}
          </div>

          <textarea
            aria-label={lang === 'vi' ? 'Đặc tả JSON' : 'Format Spec JSON'}
            value={rawJson}
            onChange={(e) => {
              setRawJson(e.target.value);
              setSavedAt(null);
            }}
            spellCheck={false}
            style={s.textarea}
          />

          {check.valid ? (
            <div style={s.okBanner} data-testid="format-spec-valid">
              {`PASS · ${check.spec?.id}@${check.spec?.version} · lossless indexed_v1`}
            </div>
          ) : (
            <div style={s.errBanner} data-testid="format-spec-error">
              {check.error}
            </div>
          )}

          {check.valid && layoutSegments.length > 0 && (
            <div style={s.byteBar} data-testid="format-byte-layout">
              {layoutSegments.map((seg, i) => (
                <span key={`${seg}-${i}`} style={s.segment}>
                  {seg}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default FormatSpecDesigner;
