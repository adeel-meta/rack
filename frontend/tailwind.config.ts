import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        allrack: {
          bg: "#f8f9ff",
          navy: "#0b1c30",
          slate: "#434655",
          muted: "#737686",
          cobalt: "#004ac6",
          cobaltDark: "#003594",
          cobaltLight: "#adc6ff",
          tint: "#eff4ff",
          mint: "#4edea3",
          teal: "#006a63",
          tealAlt: "#007a68",
          crimson: "#ba1a1a",
          coral: "#ffb4ab",
          amber: "#ffb95f",
          gold: "#ca8100",
          goldDark: "#472a00",
        },
      },
    },
  },
  plugins: [],
};

export default config;
