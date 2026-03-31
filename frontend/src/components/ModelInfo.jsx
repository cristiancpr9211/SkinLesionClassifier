import { useEffect, useState } from 'react'
import { obtenerInfoModelo } from '../api/client'
import { Cpu, Zap, Shield } from 'lucide-react'

export default function ModelInfo() {
  const [info, setInfo] = useState(null)

  useEffect(() => {
    obtenerInfoModelo().then(setInfo).catch(() => {})
  }, [])

  if (!info) return null

  return (
    <div className="card model-info">
      <div className="model-info-header">
        <Cpu size={16} color="#6366f1" />
        <span className="model-info-title">
          {info.modelo} · {info.parametros} parámetros · {info.tamanio_mb}MB
        </span>
        <span className="auc-badge">AUC {info.auc}</span>
      </div>
      <div className="tecnicas">
        {info.tecnicas.map(t => (
          <span key={t} className="tecnica-tag">{t}</span>
        ))}
      </div>
    </div>
  )
}