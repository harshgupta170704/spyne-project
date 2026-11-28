/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
      },
      colors: {
        spyne: {
          50: "#eef4ff",
          100: "#dae7ff",
          500: "#2563eb",
          600: "#1d4ed8",
          700: "#1e40af",
          950: "#0b132b",
        },
        whatsapp: {
          teal: "#075e54",
          green: "#128c7e",
          accent: "#25d366",
          bubbleOut: "#d9fdd3",
          bg: "#efeae2",
        },
      },
    },
  },
  plugins: [],
};
