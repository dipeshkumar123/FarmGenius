// src/components/ui/PageHeader.tsx
import type { ReactNode } from 'react';

interface PageHeaderProps {
  title: ReactNode;
  /** A short line under the title, in plain language. */
  subtitle?: ReactNode;
  /** Place, date and source line. Sits under the title in muted type. */
  meta?: ReactNode;
  /** Optional element pinned to the right of the title (a count, a status, an action). */
  aside?: ReactNode;
  className?: string;
}

/**
 * The masthead every page opens with: a heavy ink rule, a tight display line
 * and a quiet meta line. Keeping this in one place is what makes the app read
 * as a single publication rather than eight separate screens.
 */
export default function PageHeader({
  title,
  subtitle,
  meta,
  aside,
  className = '',
}: PageHeaderProps) {
  return (
    <header className={`border-b-2 border-ink pb-3 mb-5 ${className}`}>
      <div className="flex items-start justify-between gap-3">
        <h1 className="font-poppins font-extrabold text-[1.7rem] sm:text-[2.15rem] leading-[1.05] tracking-tight text-ink">
          {title}
        </h1>
        {aside && <div className="shrink-0">{aside}</div>}
      </div>
      {meta && <div className="masthead-meta">{meta}</div>}
      {subtitle && (
        <p className="mt-2 font-noto text-sm leading-snug text-ink-mute">{subtitle}</p>
      )}
    </header>
  );
}
