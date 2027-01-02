import { useCallback, useEffect, useState } from "react";

export type DataForgeTheme = "light" | "dark";

export const THEME_STORAGE_KEY = "dataforge.desktop.theme.v2";

function readInitialTheme(): DataForgeTheme {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage access errors in restricted WebViews
  }
  return "dark";
}

export function useTheme() {
  const [theme, setThemeState] = useState<DataForgeTheme>(readInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage write errors
    }
  }, [theme]);

  const setTheme = useCallback((next: DataForgeTheme) => {
    setThemeState(next);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  return { theme, setTheme, toggleTheme };
}

export function getChartThemeColors(theme: DataForgeTheme) {
  return theme === "dark"
    ? {
        grid: "#262b42",
        tick: "#94a3b8",
        accent: "#6366f1",
        accentFill: "rgba(99, 102, 241, 0.16)",
      }
    : {
        grid: "#eaedf7",
        tick: "#64748b",
        accent: "#4f46e5",
        accentFill: "rgba(79, 70, 229, 0.10)",
      };
}
