import { useState } from 'react'
import ImageUploader from './components/ImageUploader'
import ResultCard    from './components/ResultCard'
import ModelInfo     from './components/ModelInfo'
import { clasificarImagen } from './api/client'
import { Activity } from 'lucide-react'
import './App.css'

export default function App() {
  const [resultado, setResultado] = useState(null)
  const [cargando,  setCargando]  = useState(false)
  const [error,     setError]     = useState(null)

  const handleImage = async (file) => {
    setCargando(true)
    setError(null)
    setResultado(null)
    try {
      const data = await clasificarImagen(file)
      setResultado(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setCargando(false)
    }
  }

  return (
    <div className="app">
      <header className="header">
  <div className="header-icon">
    <Activity size={18} color="var(--accent)" />
  </div>
  <div>
    <h1>Skin Lesion Classifier</h1>
    <p className="subtitle">EfficientNet-B0 · Grad-CAM · Transfer Learning</p>
  </div>
  <span className="badge">AUC 0.9382</span>
</header>

      <main className="main">
        <ModelInfo />
        <ImageUploader onImageSelected={handleImage} cargando={cargando} />
        {error     && <div className="error-box">{error}</div>}
        {resultado && <ResultCard resultado={resultado} />}
      </main>

      <footer className="footer">
        CristianPlata &copy; 2024 ·
      </footer>
    </div>
  )
}
