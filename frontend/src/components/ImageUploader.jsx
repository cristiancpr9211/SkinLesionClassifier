import { useState, useRef } from 'react'
import { Upload, ImageIcon } from 'lucide-react'

export default function ImageUploader({ onImageSelected, cargando }) {
  const [preview, setPreview]   = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const inputRef = useRef()

  const handleFile = (file) => {
    if (!file || !file.type.startsWith('image/')) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    onImageSelected(file)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    handleFile(e.dataTransfer.files[0])
  }

  return (
    <div className="card">
      <h2>Imagen dermatológica</h2>

      <div
        className={`dropzone ${isDragging ? 'dragging' : ''} ${preview ? 'has-image' : ''}`}
        onClick={() => !cargando && inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true) }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        {preview ? (
          <img src={preview} alt="Preview" className="preview-img" />
        ) : (
          <div className="dropzone-placeholder">
  <div className="upload-icon">
    <Upload size={20} />
  </div>
  <p>Cargar imagen</p>
  <span>Arrastra aquí o haz click</span>
  <span className="formats">JPG · PNG · máx 10MB</span>
</div>
        )}

        {cargando && (
          <div className="dropzone-overlay">
  <div className="scan-line" />
  <span>Analizando lesión...</span>
</div>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        style={{ display: 'none' }}
        onChange={(e) => handleFile(e.target.files[0])}
      />

      {preview && !cargando && (
        <button
          className="btn-secondary"
          onClick={() => { setPreview(null) }}
        >
          Cambiar imagen
        </button>
      )}
    </div>
  )
}