/** The DroneLab mark, traced from the logo artwork. Inherits the text color. */
export function DroneLabMark({ className }: { className?: string }) {
  return (
    <svg viewBox="160 160 704 704" className={className} aria-hidden="true">
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="26"
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M373.1 398.7A105.4 105.4 0 1 1 397.6 374.3C440 410 475 429 512 429C549 429 584 410 625.3 374.3A105.4 105.4 0 1 1 649.9 398.8C615 436 595 476 595 512C595 548 615 590 649.3 626.4A105.4 105.4 0 1 1 625.3 650.6C584 615 548 595 512 595C476 595 440 615 397.7 650.6A105.4 105.4 0 1 1 373.7 626.4C408 590 429 548 429 512C429 476 408 436 373.1 398.7Z"
      />
      <circle cx="512" cy="512" r="32" fill="currentColor" />
    </svg>
  )
}
