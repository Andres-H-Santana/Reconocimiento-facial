import gradio as gr
import cv2
import numpy as np

def analizar_rostro(imagen):
    if imagen is None:
        return None, "No hay imagen", None
    
    try:
        # Convertir imagen
        if isinstance(imagen, np.ndarray):
            if len(imagen.shape) == 3:
                img_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
                img_gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
            else:
                img_rgb = imagen
                img_gray = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)
        else:
            return imagen, "Formato no soportado", None
        
        # Detectar rostro
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        rostros = cascade.detectMultiScale(img_gray, 1.1, 4)
        
        if len(rostros) == 0:
            return img_rgb, "No se detecto rostro", None
        
        x, y, w, h = rostros[0]
        rostro = img_gray[y:y+h, x:x+w]
        
        # Analizar
        brillo = np.mean(rostro)
        contraste = np.std(rostro)
        
        if brillo > 150 and contraste > 50:
            emocion = "Feliz"
            confianza = 85
        elif brillo < 80:
            emocion = "Triste"
            confianza = 75
        elif contraste > 80:
            emocion = "Sorprendido"
            confianza = 80
        else:
            emocion = "Neutral"
            confianza = 70
        
        proporcion = w / h
        genero = "Hombre" if proporcion > 0.8 else "Mujer"
        edad = int(25 + (contraste / 10))
        edad = max(18, min(60, edad))
        
        # Resultado HTML
        html = f"""
        <div style="background: linear-gradient(135deg, #667eea, #764ba2);
                    padding: 20px; border-radius: 15px; text-align: center; color: white;">
            <h2>{emocion}</h2>
            <p>Confianza: {confianza}%</p>
            <hr>
            <p>{genero}</p>
            <p>Edad: {edad} años</p>
        </div>
        """
        
        # Dibujar en imagen
        cv2.rectangle(img_rgb, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(img_rgb, emocion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return img_rgb, html, edad
        
    except Exception as e:
        return imagen, f"Error: {str(e)}", None

# Interfaz
with gr.Blocks(title="Reconocimiento Facial") as demo:
    gr.Markdown("# Reconocimiento Facial\n### Deteccion de Emociones | Genero | Edad")
    
    with gr.Tabs():
        with gr.TabItem("Camara"):
            cam = gr.Image(source="webcam", streaming=True, height=400)
            with gr.Row():
                out_img = gr.Image(label="Analisis", height=300)
                out_html = gr.HTML()
                out_edad = gr.Number(label="Edad")
            cam.stream(analizar_rostro, inputs=cam, outputs=[out_img, out_html, out_edad])
        
        with gr.TabItem("Imagen"):
            img = gr.Image(height=400)
            btn = gr.Button("Analizar")
            with gr.Row():
                out_img2 = gr.Image(label="Resultado", height=300)
                out_html2 = gr.HTML()
                out_edad2 = gr.Number(label="Edad")
            btn.click(analizar_rostro, inputs=img, outputs=[out_img2, out_html2, out_edad2])

demo.launch()