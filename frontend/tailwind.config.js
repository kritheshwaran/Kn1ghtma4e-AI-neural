/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#0b0f17',
          900: '#111722',
          800: '#171e2c',
          700: '#222b3d',
          600: '#2f3a50',
          500: '#44526d',
          400: '#7b89a3',
          300: '#a7b2c7',
          200: '#d0d7e4',
        },
        accent: {
          300: '#99f6e4',
          400: '#5eead4',
          500: '#2dd4bf',
          600: '#14b8a6',
        },
        warn: {
          400: '#fbbf24',
          500: '#f59e0b',
        },
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
    },
  },
  plugins: [],
};
