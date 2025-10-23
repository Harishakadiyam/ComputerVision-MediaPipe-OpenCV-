import cv2
import matplotlib.pyplot as plt
src = cv2.imread(r'C:\Users\Admin\AVScode\AI\OpenCV\indian-red-appl.png')

# Convert from BGR to RGB
rgb_image = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)

# Display with Matplotlib
plt.imshow(rgb_image)
plt.title("RGB Image for Matplotlib")
plt.axis('off')
plt.show()