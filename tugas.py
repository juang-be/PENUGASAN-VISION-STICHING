import cv2
import numpy as np
import glob
import os
from PIL import Image
#halooo
# 1. Baca GPS dari Gambar pake exiftool
def get_gps_latitude(file_path):
    try:
        image = Image.open(file_path)
        exif_data = image._getexif()
        
        if exif_data is None:
            return 0.0
            
        gps_data = exif_data.get(34853, {})
        lat_value = gps_data.get(2)
        
        if lat_value is None:
            return 0.0
            
        degrees = float(lat_value[0])
        minutes = float(lat_value[1]) / 60
        seconds = float(lat_value[2]) / 3600
        latitude = degrees + minutes + seconds
        direction = gps_data.get(1)
        
        if direction == 'S':
            latitude = latitude * -1
        return latitude
    except:
        return 0.0

# 2. Buat Blending untuk nge halusin gambar 
def create_mask(height, width):
    mask_base = np.ones((height, width), dtype=np.float32)
    # Beri efek blur yang kuat supaya pinggirannya memudar
    smoothed_mask = cv2.GaussianBlur(mask_base, (0, 0), 40)
    return smoothed_mask

# program utama
def main():
    image_folder = "gopro"
    all_files = glob.glob(image_folder + "/*.JPG")
    
    # 3. Urutkan berdasarkan koordinat GPS dari yang paling besar ke kecil (Utara ke Selatan)
    all_files.sort(key=get_gps_latitude, reverse=True)
    
    image_list = []
    for path in all_files:
        original_image = cv2.imread(path)
        if original_image is not None:
            image_list.append(original_image)
            file_name = os.path.basename(path)
    num_images = len(image_list)
    # 4. resize gambar
    resized_images = []
    scale = 0.20 # bebas sekuat laptop aja
    
    for image in image_list:
        height = image.shape[0]
        width = image.shape[1]
        new_size = (int(width * scale), int(height * scale))
        result_image = cv2.resize(image, new_size)
        resized_images.append(result_image)
        
    # 5. Cari Titik Fitur (SIFT)
    sift = cv2.SIFT_create(2000)
    all_keypoints = []
    all_descriptors = []
    
    for i in range(num_images):
        image = resized_images[i]
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Buat masker hitam putih murni
        _, binary_mask = cv2.threshold(gray_image, 1, 255, cv2.THRESH_BINARY)
        
        keypoints, descriptors = sift.detectAndCompute(gray_image, binary_mask)
        all_keypoints.append(keypoints)
        all_descriptors.append(descriptors)
        print("Gambar", i, "punya", len(keypoints), "titik unik")
        
    # 6. Tahap Pencocokan
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    global_transforms = [np.eye(3, dtype=np.float64)] # Gambar pertama tidak bergeser
    
    for i in range(1, num_images):
        prev_descriptors = all_descriptors[i - 1]
        curr_descriptors = all_descriptors[i]
        
        all_matches = matcher.knnMatch(curr_descriptors, prev_descriptors, k=2)
        
        # 7. Filter titik yang benar-benar mirip saja
        good_matches = []
        for match1, match2 in all_matches:
            if match1.distance < 0.72 * match2.distance:
                good_matches.append(match1)
                
        print("Gambar", i, "punya", len(good_matches), "kecocokan")
        
        # 8. Ambil koordinat titik yang cocok
        src_pts = []
        dst_pts = []
        for match in good_matches:
            curr_coord = all_keypoints[i][match.queryIdx].pt
            prev_coord = all_keypoints[i - 1][match.trainIdx].pt
            src_pts.append(curr_coord)
            dst_pts.append(prev_coord)
            
        src_pts = np.float32(src_pts).reshape(-1, 1, 2)
        dst_pts = np.float32(dst_pts).reshape(-1, 1, 2)
        
        # 8. Hitung rumus pergeserannya
        transform_matrix, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        
        if transform_matrix is not None:
            # Ubah jadi matriks 3x3 agar bisa dikali
            bottom_row = np.array([[0, 0, 1]])
            transform_3x3 = np.vstack([transform_matrix, bottom_row])
        else:
            transform_3x3 = np.eye(3)
            
        prev_transform = global_transforms[i - 1]
        final_transform = np.dot(prev_transform, transform_3x3)
        global_transforms.append(final_transform)

    # 9. buat kanvas gede nilai tetap
    canvas_width = 6000
    canvas_height = 6000
    
    # Geser semua gambar ke tengah kanvas agar tidak terpotong (Offset)
    offset_x = 2000
    offset_y = 2000
    offset_matrix = np.array([
        [1, 0, offset_x],
        [0, 1, offset_y],
        [0, 0, 1]
    ], dtype=np.float64)
    
    color_canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.float64)
    weight_canvas = np.zeros((canvas_height, canvas_width), dtype=np.float64)
    
    # 10. Tahap Menempelkan Gambar ke Kanvas
    for i in range(num_images):
        image = resized_images[i]
        transform = global_transforms[i]
        img_height = image.shape[0]
        img_width = image.shape[1]
        final_matrix = np.dot(offset_matrix, transform)
        # Tempel gambar
        warped_image = cv2.warpPerspective(image, final_matrix, (canvas_width, canvas_height))
        # Tempel masker
        mask = create_mask(img_height, img_width)
        warped_mask = cv2.warpPerspective(mask, final_matrix, (canvas_width, canvas_height))
        # Campurkan ke kanvas
        for channel in range(3): # B, G, R
            color_canvas[:, :, channel] += warped_image[:, :, channel] * warped_mask
        weight_canvas += warped_mask
        print("Gambar", i, "selesai digabung")
    # Tahap Merapikan Hasil Akhir
    weight_canvas[weight_canvas == 0] = 1 # Hindari pembagian dengan nol
    
    for channel in range(3):
        color_canvas[:, :, channel] = color_canvas[:, :, channel] / weight_canvas
        
    final_result = np.clip(color_canvas, 0, 255).astype(np.uint8)
    
    cv2.imwrite("orthomosaic.jpg", final_result)
    print("Gambar tersimpan sebagai orthomosaic.jpg")

if __name__ == "__main__":
    main()