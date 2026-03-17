import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
import streamlit as st
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

model = load_model (r'C:\Users\HP\Downloads\invoice.keras')

data_cat=['Entertainment', 'OfficeSupplies', 'Travel', 'Utilities']
img_height=64
img_width=64


image = r"C:\Users\HP\Downloads\water1.jpeg"
image_load= tf.keras.utils.load_img(image, target_size=(img_height, img_width))
img_arr = tf.keras.utils.img_to_array(image_load)
img_bat = tf.expand_dims(img_arr, 0)

predict=model.predict(img_bat)

score=tf.nn.softmax(predict)
st.image(image)
st.write('Invoice Type is {} with accuracy of {:.2f}%'.format(data_cat[np.argmax(score)], np.max(score)*100))

