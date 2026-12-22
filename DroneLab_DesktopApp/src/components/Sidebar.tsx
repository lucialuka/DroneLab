import React from 'react';
import {
  Monitor,
  HardDriveDownload,
  RefreshCw,
  FolderCode,
  BookOpen,
  X,
} from 'lucide-react';

export type NavTab = 'panel' | 'builds' | 'updates' | 'source' | 'guide';

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  version: string;
  archSummary: string;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'panel', label: 'Desktop Panel', icon: Monitor },
  { id: 'builds', label: 'macOS Builds (.dmg)', icon: HardDriveDownload },
  { id: 'updates', label: 'Update & Scale', icon: RefreshCw },
  { id: 'source', label: 'Source Explorer', icon: FolderCode },
  { id: 'guide', label: 'Packaging Guide', icon: BookOpen },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  version,
  archSummary,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-[#0D0F14] border-r border-white/[0.08]">
      <div>
        <div className="flex items-center justify-between px-5 h-16 border-b border-white/[0.08]">
          <div className="flex items-center gap-3 min-w-0">
            <img
              src="/src/assets/images/dronelab_mac_icon_1797944273981.jpg"
              alt="DroneLab macOS application icon"
              referrerPolicy="no-referrer"
              className="h-8 w-8 rounded-[8px] object-cover border border-white/15 shrink-0"
            />
            <span className="text-[15px] font-semibold tracking-tight text-white whitespace-nowrap truncate">
              DroneLab Desktop
            </span>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="lg:hidden p-2 rounded-md text-slate-400 hover:text-white hover:bg-white/[0.06] transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav aria-label="Workspace sections" className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectTab(item.id);
                  onCloseMobile();
                }}
                aria-current={active ? 'page' : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-[13.5px] font-medium transition-colors whitespace-nowrap text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                  active
                    ? 'bg-blue-600/15 text-white border border-blue-500/30'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-white/[0.04] border border-transparent'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="p-4 border-t border-white/[0.08] space-y-1.5 text-xs text-slate-400">
        <div className="font-mono text-slate-300 tabular-nums">
          v{version} · {archSummary}
        </div>
        <div className="text-slate-500 truncate">github.com/lucialuka/DroneLab</div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block w-64 shrink-0 h-screen sticky top-0">{navContent}</aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-64 max-w-[82vw] h-full">{navContent}</aside>
        </div>
      )}
    </>
  );
}
