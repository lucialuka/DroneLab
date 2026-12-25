import { useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { FileImportIcon } from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'

export interface ImportCadCardProps {
  title?: string
  formatsLabel?: string
  accept?: string
  busy?: boolean
  busyLabel?: string
  buttonLabel?: string
  onFileSelected: (file: File) => void | Promise<void>
}

/**
 * Req #6 — Apple Design Familiar Import Affordance:
 * Uses `FileImportIcon` (inward arrow into document) + explicit `"Import"` label
 * instead of the outbound `Upload01Icon` + `"Upload"`, aligning icon direction
 * and copy with bringing local CAD/mesh files into DroneLab's workspace.
 */
export function ImportCadCard({
  title = 'Import CAD / Model',
  formatsLabel = 'URDF, SDF, MJCF, STL, OBJ, GLB, STEP, USD, PX4',
  accept = '.urdf,.xacro,.sdf,.xml,.stl,.obj,.dae,.gltf,.glb,.ply,.3mf,.step,.stp,.igs,.usd,.usda,.json,.param',
  busy = false,
  busyLabel = 'Importing…',
  buttonLabel = 'Import',
  onFileSelected,
}: ImportCadCardProps) {
  const [dragOver, setDragOver] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleFile = (file: File | undefined) => {
    if (!file || busy) return
    void onFileSelected(file)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        if (!busy) setDragOver(true)
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragOver(false)
        handleFile(e.dataTransfer.files?.[0])
      }}
      className={`rounded-xl border border-dashed p-3 transition-all duration-150 ${
        dragOver
          ? 'border-accent bg-accent/12 shadow-[0_0_0_1px_rgba(217,119,87,0.25)]'
          : 'border-white/15 bg-white/[0.025] hover:border-white/25 hover:bg-white/[0.04]'
      }`}
    >
      <div className="flex items-center justify-between gap-2.5">
        <div className="min-w-0 flex-1">
          <div className="text-[12.5px] font-semibold tracking-[-0.01em] text-ink">
            {dragOver ? 'Drop file to import' : title}
          </div>
          <div className="mt-0.5 truncate text-[10.5px] text-muted" title={formatsLabel}>
            {formatsLabel}
          </div>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          disabled={busy}
          aria-label={`${buttonLabel} ${title}`}
          onClick={() => fileInputRef.current?.click()}
          className="shrink-0 bg-white/[0.12] text-ink hover:bg-white/[0.18]"
          icon={<HugeiconsIcon icon={FileImportIcon} />}
          iconPosition="start"
        >
          {busy ? busyLabel : buttonLabel}
        </GlassButton>
        <input
          ref={fileInputRef}
          type="file"
          className="hidden"
          accept={accept}
          onChange={(e) => {
            handleFile(e.target.files?.[0])
            e.target.value = ''
          }}
        />
      </div>
    </div>
  )
}
