import { AlertTriangle, CheckCircle, Info } from 'lucide-react'

export default function ResultCard({ resultado }) {
  const { label, label_name, confidence, advice, gradcam_img } = resultado
  const esMaligno = label === 1
  const pct = Math.round(confidence * 100)

  return (
    <div className="card result-card">
      <h2>Resultado del análisis</h2>

      {/* Diagnóstico principal */}
      <div className={`diagnosis ${esMaligno ? 'malign' : 'benign'}`}>
        {esMaligno
          ? <AlertTriangle size={28} />
          : <CheckCircle size={28} />
        }
        <div className="diagnosis-text">
          <span className="diagnosis-label">{label_name}</span>
          <span className="diagnosis-conf">{pct}% de confianza</span>
        </div>
      </div>

      {/* Barra de confianza */}
      <div className="confidence-bar-wrap">
        <div className="confidence-bar-labels">
          <span>Benigno</span>
          <span>Maligno</span>
        </div>
        <div className="confidence-bar-track">
          <div
            className="confidence-bar-fill"
            style={{
              width: `${resultado.probability * 100}%`,
              background: esMaligno
                ? 'linear-gradient(90deg, #22c55e, #ef4444)'
                : 'linear-gradient(90deg, #22c55e, #86efac)'
            }}
          />
          <div
            className="confidence-bar-marker"
            style={{ left: `${resultado.probability * 100}%` }}
          />
        </div>
        <div className="confidence-bar-pct">
          <span>Prob. maligno: {Math.round(resultado.probability * 100)}%</span>
        </div>
      </div>

      {/* Grad-CAM */}
      <h3>Grad-CAM — zonas de atención del modelo</h3>
      <p className="chart-subtitle">
        Rojo = alta activación · Azul = baja activación
      </p>
      <div className="gradcam-wrap">
        <img
          src={gradcam_img}
          alt="Grad-CAM heatmap"
          className="gradcam-img"
        />
      </div>

      {/* Aviso médico */}
      <div className={`advice-box ${esMaligno ? 'advice-warn' : 'advice-ok'}`}>
        <Info size={15} />
        <p>{advice}</p>
      </div>

      {/* Disclaimer */}
      <p className="disclaimer">
        ⚠️ Este análisis es orientativo y no reemplaza el diagnóstico médico profesional.
      </p>
    </div>
  )
}