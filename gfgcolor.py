import cv2
src = cv2.imread(r'C:\Users\Admin\AVScode\AI\OpenCV\indian-red-appl.png')  # Read the image

# Convert to Grayscale
gray_image = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

# Display
cv2.imshow("grayscale Image", gray_image)
cv2.waitKey(0)
cv2.destroyAllWindows()