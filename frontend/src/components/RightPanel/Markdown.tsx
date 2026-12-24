import { Fragment, type ReactNode } from 'react'

/** Small, safe renderer for Lucia's replies: paragraphs, lists, headings, code, bold and italic. */

function inline(text: string): ReactNode[] {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g).map((part, i) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code key={i} className="rounded bg-white/10 px-1 py-px text-[0.9em]">
          {part.slice(1, -1)}
        </code>
      )
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) return <strong key={i}>{part.slice(2, -2)}</strong>
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>
    return <Fragment key={i}>{part}</Fragment>
  })
}

export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = []
  const lines = text.split('\n')
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    const key = blocks.length
    if (line.startsWith('```')) {
      const code: string[] = []
      for (i++; i < lines.length && !lines[i].startsWith('```'); i++) code.push(lines[i])
      i++
      blocks.push(
        <pre key={key} className="overflow-x-auto rounded-lg bg-white/[0.06] p-2 text-[11px] leading-relaxed">
          {code.join('\n')}
        </pre>,
      )
    } else if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line)
      const items: string[] = []
      for (; i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i]); i++) {
        items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ''))
      }
      const Tag = ordered ? 'ol' : 'ul'
      blocks.push(
        <Tag key={key} className={`flex flex-col gap-1 pl-4 ${ordered ? 'list-decimal' : 'list-disc'}`}>
          {items.map((item, n) => (
            <li key={n}>{inline(item)}</li>
          ))}
        </Tag>,
      )
    } else if (/^#{1,4}\s+/.test(line)) {
      blocks.push(<h3 key={key}>{inline(line.replace(/^#+\s+/, ''))}</h3>)
      i++
    } else if (line.trim()) {
      blocks.push(<p key={key}>{inline(line)}</p>)
      i++
    } else {
      i++
    }
  }
  return <div className="flex flex-col gap-2 break-words">{blocks}</div>
}
