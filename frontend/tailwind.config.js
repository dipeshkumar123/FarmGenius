/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Deep forest ink — the "printed" colour of the whole interface.
        ink: {
          DEFAULT: '#10241A',
          soft: '#2C3B31',
          mute: '#5B6B5F',
          line: '#C9D3BF',
        },
        primary: {
          DEFAULT: '#17603A',
          light: '#2E8B57',
          dark: '#0E4227',
        },
        secondary: {
          DEFAULT: '#4C7A3F',
        },
        accent: {
          DEFAULT: '#E9A11B',
          dark: '#C4800D',
        },
        bg: {
          DEFAULT: '#EFF2E7',
          warm: '#E6EBD9',
        },
        surface: {
          DEFAULT: '#FBFCF6',
          variant: '#E4EADB',
        },
        soil: {
          DEFAULT: '#6B4A32',
          light: '#A1887F',
          dark: '#4E342E',
        },
        harvest: {
          DEFAULT: '#B84A22',
          light: '#D46A3F',
          dark: '#8F3617',
        },
        sky: {
          DEFAULT: '#1F5B72',
          light: '#3E8AA5',
          dark: '#123C4C',
        },
        text: {
          primary: '#10241A',
          secondary: '#5B6B5F',
          on_primary: '#FBFCF6',
        },
        farm: {
          error: '#A82A22',
          warning: '#B84A22',
          success: '#1F7047',
          divider: '#D3DCC7',
          info: '#1F5B72',
        },
      },
      fontFamily: {
        // Existing pages use font-poppins / font-noto; both now resolve to the
        // same Indian grotesque so the whole app shares one voice.
        poppins: ['Mukta', 'Noto Sans Devanagari', 'Noto Sans', 'sans-serif'],
        noto: ['Mukta', 'Noto Sans Devanagari', 'Noto Sans', 'sans-serif'],
        num: ['Newsreader', 'Georgia', 'serif'],
      },
      borderRadius: {
        sm: '6px',
        md: '10px',
        lg: '14px',
        full: '100px',
      },
      boxShadow: {
        card: '0 1px 2px rgba(16, 36, 26, 0.05)',
        'card-hover': '0 2px 3px rgba(16, 36, 26, 0.08), 0 12px 28px -18px rgba(16, 36, 26, 0.35)',
        accent: '0 2px 0 0 #C4800D',
        blue: '0 2px 0 0 #123C4C',
        stamp: '3px 3px 0 0 rgba(16, 36, 26, 0.9)',
      },
      backgroundImage: {
        'gradient-primary': 'linear-gradient(180deg, #17603A 0%, #0E4227 100%)',
        'gradient-accent': 'linear-gradient(180deg, #E9A11B 0%, #C4800D 100%)',
        'gradient-sky': 'linear-gradient(180deg, #1F5B72 0%, #123C4C 100%)',
        'gradient-earth': 'linear-gradient(180deg, #4C7A3F 0%, #17603A 100%)',
        'gradient-card': 'none',
      },
      animation: {
        'fade-in': 'fadeIn 0.3s ease-out',
        'slide-up': 'slideUp 0.35s ease-out',
        'slide-in-right': 'slideInRight 0.3s ease-out',
        'pulse-green': 'pulseGreen 2s ease-in-out infinite',
        'shimmer': 'shimmer 1.5s linear infinite',
        'wave': 'wave 1.2s ease-in-out infinite',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(16px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        slideInRight: {
          '0%': { opacity: '0', transform: 'translateX(16px)' },
          '100%': { opacity: '1', transform: 'translateX(0)' },
        },
        pulseGreen: {
          '0%, 100%': { boxShadow: '0 0 0 0 rgba(23, 96, 58, 0.4)' },
          '50%': { boxShadow: '0 0 0 10px rgba(23, 96, 58, 0)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
        wave: {
          '0%, 100%': { transform: 'scaleY(0.5)' },
          '50%': { transform: 'scaleY(1.5)' },
        },
      },
    },
  },
  plugins: [],
}
