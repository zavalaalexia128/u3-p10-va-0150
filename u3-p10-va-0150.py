# Zavala Medina | NC= 0150

import cv2
import numpy as np

# 1. Cargar la imagen original
imagen_original = cv2.imread('original.jpg')

# Verificar que la imagen exista en la carpeta del proyecto
if imagen_original is None:
    print("Error: No se encontró 'original.jpg' en la carpeta del proyecto.")
    exit()

# ---------------------------------------------------------
# FILTRO 1: Desenfoque Gaussiano (Gaussian Blur)
# ---------------------------------------------------------
# Utiliza una campana de Gauss (kernel 15x15) dando más peso al píxel central
desenfoque_gaussiano = cv2.GaussianBlur(imagen_original, (15, 15), 0)
cv2.imwrite('1_desenfoque_gaussiano.jpg', desenfoque_gaussiano)

# ---------------------------------------------------------
# FILTRO 2: Convolución 2D Personalizada (Filter2D)
# ---------------------------------------------------------
# Matriz (kernel) de 9x9 llena de unos dividida entre 81 para normalizar el brillo
kernel_convolucion = np.ones((9, 9), np.float32) / 81
convolucion = cv2.filter2D(imagen_original, -1, kernel_convolucion)
cv2.imwrite('2_convolucion.jpg', convolucion)

# ---------------------------------------------------------
# FILTRO 3: Desenfoque de Caja / Promedio (Box Blur)
# ---------------------------------------------------------
# Promedia todos los píxeles vecinos dentro de una ventana de 15x15 con el mismo peso
desenfoque_caja = cv2.blur(imagen_original, (15, 15))
cv2.imwrite('3_desenfoque_caja.jpg', desenfoque_caja)

# ---------------------------------------------------------
# FILTRO 4: Desenfoque de Mediana (Median Blur)
# ---------------------------------------------------------
# Ordena los valores vecinos (kernel 15) y toma el valor central (elimina ruido puntual)
desenfoque_mediana = cv2.medianBlur(imagen_original, 15)
cv2.imwrite('4_desenfoque_mediana.jpg', desenfoque_mediana)

# ---------------------------------------------------------
# Visualización en ventanas (presiona cualquier tecla para cerrar)
# ---------------------------------------------------------
cv2.imshow('Original - #59 Elizabeth Blackwell (0150)', imagen_original)
cv2.imshow('1. Desenfoque Gaussiano', desenfoque_gaussiano)
cv2.imshow('2. Convolucion 2D', convolucion)
cv2.imshow('3. Desenfoque de Caja', desenfoque_caja)
cv2.imshow('4. Desenfoque de Mediana', desenfoque_mediana)

print("Proceso finalizado con éxito. Las 4 imágenes se guardaron en la carpeta.")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Zavala Medina | NC= 0150")
