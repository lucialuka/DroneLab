import fs from 'fs';
import path from 'path';
import { RuntimeLogEntry } from '../../shared/types';

export interface RollingLoggerOptions {
  logsDir: string;
  fileName?: string;
  maxBytes?: number;
  maxBackups?: number;
}

export class RollingFileLogger {
  private readonly logsDir: string;
  private readonly filePath: string;
  private readonly maxBytes: number;
  private readonly maxBackups: number;

  constructor(opts: RollingLoggerOptions) {
    this.logsDir = opts.logsDir;
    this.filePath = path.join(opts.logsDir, opts.fileName ?? 'dronelab-desktop.log');
    this.maxBytes = opts.maxBytes ?? 2 * 1024 * 1024; // 2 MB
    this.maxBackups = opts.maxBackups ?? 3;
  }

  getLogsDir(): string {
    return this.logsDir;
  }

  getLogFilePath(): string {
    return this.filePath;
  }

  write(entry: RuntimeLogEntry): void {
    try {
      fs.mkdirSync(this.logsDir, { recursive: true });
      this.rotateIfNeeded();
      const line = `${entry.timestamp} [${entry.level.toUpperCase()}] [${entry.source}] ${entry.message.replace(/\r?\n/g, ' ')}\n`;
      fs.appendFileSync(this.filePath, line, 'utf-8');
    } catch {
      // Never crash the app if logging fails (e.g. disk full or read-only volume)
    }
  }

  private rotateIfNeeded(): void {
    if (!fs.existsSync(this.filePath)) return;
    const stat = fs.statSync(this.filePath);
    if (stat.size < this.maxBytes) return;

    for (let i = this.maxBackups - 1; i >= 1; i--) {
      const src = `${this.filePath}.${i}`;
      const dst = `${this.filePath}.${i + 1}`;
      if (fs.existsSync(src)) {
        fs.renameSync(src, dst);
      }
    }
    fs.renameSync(this.filePath, `${this.filePath}.1`);
  }
}
