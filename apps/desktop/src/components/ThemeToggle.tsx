import type { DataForgeTheme } from "../hooks/useTheme";
import { useI18n } from "../i18n";
import type { Theme } from "../shell/ShellShared";

interface ThemeToggleProps {
  theme: Theme | DataForgeTheme;
  onChange: (next: DataForgeTheme) => void;
  compact?: boolean;
}

export function ThemeToggle({ theme, onChange, compact = false }: ThemeToggleProps) {
  const { language } = useI18n();
  const isVi = language === "vi";

  return (
    <div className="df-seg-group" role="group" aria-label={isVi ? "Chủ đề giao diện" : "Theme"}>
      <button
        type="button"
        className={`df-seg-btn${theme === "light" ? " is-active" : ""}`}
        aria-pressed={theme === "light"}
        onClick={() => onChange("light")}
        title={isVi ? "Giao diện sáng" : "Light theme"}
      >
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
        </svg>
        {!compact && <span>{isVi ? "Sáng" : "Light"}</span>}
      </button>

      <button
        type="button"
        className={`df-seg-btn${theme === "dark" ? " is-active" : ""}`}
        aria-pressed={theme === "dark"}
        onClick={() => onChange("dark")}
        title={isVi ? "Giao diện tối" : "Dark theme"}
      >
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
        </svg>
        {!compact && <span>{isVi ? "Tối" : "Dark"}</span>}
      </button>
    </div>
  );
}
