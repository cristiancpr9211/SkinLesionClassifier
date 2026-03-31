const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export const clasificarImagen = async (file) => {
  const formData = new FormData()
  formData.append('file', file)

  const response = await fetch(`${BASE_URL}/api/predict`, {
    method: 'POST',
    body: formData,
    // No ponemos Content-Type — el browser lo setea automáticamente
    // con el boundary correcto para multipart/form-data
  })

  if (!response.ok) {
    const error = await response.json()
    throw new Error(error.detail || 'Error del servidor')
  }

  return response.json()
}

export const obtenerInfoModelo = async () => {
  const response = await fetch(`${BASE_URL}/api/model/info`)
  return response.json()
}