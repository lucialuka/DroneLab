import React, { useEffect, useMemo, useState } from 'react';
import { Copy, Check, Search, FileCode2 } from 'lucide-react';

interface DesktopFile {
  path: string;
  category: 'Main Process' | 'Packaging & CI' | 'Launcher & Scripts';
  language: string;
  sizeBytes: number;
  content: string;
}

export function SourceExplorerView() {
  const [files, setFiles] = useState<DesktopFile[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState<string>('');
  const [categoryFilter, setCategoryFilter] = useState<string>('All');
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    const loadFiles = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch('/api/desktop/files');
        if (!res.ok) throw new Error('Unable to load desktop project files.');
        const data = (await res.json()) as { files: DesktopFile[] };
        if (active) {
          setFiles(data.files);
          if (data.files.length > 0) {
            const preferred =
              data.files.find((f) => f.path === 'src/main/main.ts') || data.files[0];
            setSelectedPath(preferred.path);
          }
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Failed to load desktop sources.');
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void loadFiles();
    return () => {
      active = false;
    };
  }, []);

  const filteredFiles = useMemo(() => {
    const q = query.trim().toLowerCase();
    return files.filter((file) => {
      const matchesCat = categoryFilter === 'All' || file.category === categoryFilter;
      const matchesQuery =
        !q ||
        file.path.toLowerCase().includes(q) ||
        file.category.toLowerCase().includes(q);
      return matchesCat && matchesQuery;
    });
  }, [files, query, categoryFilter]);

  const activeFile = useMemo(
    () => files.find((f) => f.path === selectedPath) || filteredFiles[0] || null,
    [files, filteredFiles, selectedPath]
  );

  const handleCopy = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-white/[0.08]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            macOS Desktop Source Explorer
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Inspect the live Electron main process, sandboxed preload bridge, auto-updater,
            Hardened Runtime entitlements, and GitHub Actions macOS matrix packaged into your
            export archive.
          </p>
        </div>
        <div className="text-xs font-mono text-slate-400 tabular-nums shrink-0">
          {files.length} source files in desktop/
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="p-4 rounded-lg bg-red-950/40 border border-red-500/30 text-xs text-red-300"
        >
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left File List */}
        <section className="lg:col-span-4 rounded-xl bg-[#111318] border border-white/[0.08] p-4 space-y-3">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              aria-label="Filter desktop source files"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter files (e.g. main.ts, dmg)…"
              className="w-full pl-8 pr-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-blue-500"
            />
          </div>

          <div className="flex flex-wrap gap-1 p-1 rounded-lg bg-[#090A0D] border border-white/[0.07]">
            {['All', 'Main Process', 'Packaging & CI', 'Launcher & Scripts'].map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategoryFilter(cat)}
                className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap ${
                  categoryFilter === cat
                    ? 'bg-[#1D2230] text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          {loading ? (
            <div className="space-y-2 py-2">
              {[1, 2, 3, 4, 5].map((i) => (
                <div key={i} className="h-9 rounded-lg bg-white/[0.04] animate-pulse" />
              ))}
            </div>
          ) : filteredFiles.length === 0 ? (
            <p className="text-xs text-slate-500 py-6 text-center">
              No files match “{query}”.
            </p>
          ) : (
            <div className="space-y-1 max-h-[520px] overflow-y-auto pr-1">
              {filteredFiles.map((file) => {
                const isSelected = activeFile?.path === file.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-lg text-left transition-colors ${
                      isSelected
                        ? 'bg-blue-600/15 text-white border border-blue-500/30'
                        : 'text-slate-300 hover:bg-white/[0.04] border border-transparent'
                    }`}
                  >
                    <span className="inline-flex items-center gap-2 min-w-0">
                      <FileCode2 className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                      <span className="font-mono text-xs truncate">{file.path}</span>
                    </span>
                    <span className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
                      {(file.sizeBytes / 1024).toFixed(1)} KB
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Right Code Viewer */}
        <section className="lg:col-span-8 rounded-xl bg-[#111318] border border-white/[0.08] overflow-hidden">
          <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-3 bg-[#14171F]">
            <div className="min-w-0">
              <div className="font-mono text-xs text-slate-100 truncate">
                desktop/{activeFile?.path || '—'}
              </div>
              {activeFile && (
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {activeFile.category} · {activeFile.language} ·{' '}
                  {activeFile.content.split('\n').length} lines
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => void handleCopy()}
              disabled={!activeFile}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#1C212E] hover:bg-[#252B3B] text-slate-200 border border-white/[0.08] transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="text-emerald-400">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy File</span>
                </>
              )}
            </button>
          </div>

          <div className="p-4 bg-[#07080B] overflow-x-auto max-h-[600px] overflow-y-auto">
            {activeFile ? (
              <pre className="font-mono text-xs leading-relaxed text-slate-200 whitespace-pre">
                {activeFile.content}
              </pre>
            ) : (
              <div className="py-12 text-center text-xs text-slate-500">
                Select a file from the left tree to inspect its source.
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
