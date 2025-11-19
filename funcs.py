import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Чтение TIF файла
def read_tiff_opencv(file_path):
    image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Не удалось загрузить изображение: {file_path}")
    print(f"Open {file_path}")
    print(f"Формат матрицы: {image.shape}")
    print(f"Тип данных: {image.dtype}")
    print(f"Диапазон значений: [{np.min(image)} - {np.max(image)}]")
    
    return image

def read_png_opencv(file_path):
    image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    
    if image is None:
        raise ValueError(f"Не удалось загрузить изображение: {file_path}")
    
    print(f"Open {file_path}")
    print(f"Формат матрицы: {image.shape}")
    print(f"Тип данных: {image.dtype}")
    print(f"Диапазон значений: [{np.min(image)} - {np.max(image)}]")
    return image


def convert_to_gray(image):
    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image
    
    return gray_image

def make_md_array(md_image, md_start, md_step):
    md_image = convert_to_gray(md_image)
    height, _ = md_image.shape
    md_array = np.zeros(height)
    y_h_lines = group_horizontal_lines(find_horizontal_black_lines(md_image, black_threshold=100))

    print(f"Растояние между горизонтальными линиями в md: {set(np.diff(y_h_lines))} ")

    top = md_start
    for i in np.arange(len(y_h_lines) - 1):
        bottom = top + md_step
        count_pix = y_h_lines[i+1] - y_h_lines[i]
        md_for_interval = np.linspace(top, bottom, count_pix)
        md_array[y_h_lines[i]:y_h_lines[i+1]] = md_for_interval
        top = bottom
    
    last_step_between_pix = np.diff(md_for_interval)[0]
    for i in np.arange(y_h_lines[-1], len(md_array), 1):
        md_array[i] = top
        top += last_step_between_pix
    
    return md_array

def get_data_image(image, width_threshold = 0.9, black_threshold = 10):
    image_split_h = split_image_by_horizontal_lines(image, black_threshold=black_threshold, width_threshold=width_threshold, )
    height_max = 0

    for i, segment in enumerate(image_split_h):
        height, width, colors = segment.shape
        if height_max < height:
            max_height_segment = segment
            height_max = height
            index = i
    print(f"индекс найденного сегмента данных: {index}")
    return max_height_segment


def delete_black_lines(image):
    if image is None or image.size == 0:
        return image
    
    if len(image.shape) == 3:
        image = convert_to_gray(image)
    
    image_processed = image.copy()
    
    if len(image_processed.shape) == 2:
        height, width = image_processed.shape
    else:
        height = image_processed.shape[0]
        width = 1
    
    if height <= 1 or width <= 1:
        return image_processed
    
    white_value = np.max(image_processed)
    
    h_lines = find_horizontal_black_lines(image_processed, width_threshold=0.90)
    
    v_lines = find_vertical_black_lines(image_processed, height_threshold=0.90)

    for y in h_lines:
        if y < height: 
            if len(image_processed.shape) == 2:
                image_processed[y, :] = white_value
            else:
                image_processed[y] = white_value
    
    for x in v_lines:
        if x < width:
            if len(image_processed.shape) == 2:
                image_processed[:, x] = white_value
            else:
                if width == 1:
                    image_processed[x] = white_value
    return image_processed

def delete_h_black_lines(image, black_threshold = 10, w_threshold=95):
    if image is None or image.size == 0:
        return image
    
    if len(image.shape) == 3:
        image = convert_to_gray(image)
    
    image_processed = image.copy()
    
    if len(image_processed.shape) == 2:
        height, width = image_processed.shape
    else:
        height = image_processed.shape[0]
        width = 1
    
    if height <= 1 or width <= 1:
        return image_processed
    
    white_value = np.max(image_processed)
    
    h_lines = find_horizontal_black_lines(image_processed, width_threshold=w_threshold, black_threshold=black_threshold)
    
    for y in h_lines:
        if y < height: 
            if len(image_processed.shape) == 2:
                image_processed[y, :] = white_value
            else:
                image_processed[y] = white_value
    
    return image_processed


def delete_v_black_lines(image, black_threshold = 10, h_threshold=95):
    if image is None or image.size == 0:
        return image
    
    if len(image.shape) == 3:
        image = convert_to_gray(image)
    
    image_processed = image.copy()
    
    if len(image_processed.shape) == 2:
        height, width = image_processed.shape
    else:
        height = image_processed.shape[0]
        width = 1
    
    if height <= 1 or width <= 1:
        return image_processed
    
    white_value = np.max(image_processed)
    
    v_lines = find_vertical_black_lines(image_processed, width_threshold=h_threshold, black_threshold=black_threshold)

    for x in v_lines:
        if x < width:
            if len(image_processed.shape) == 2:
                image_processed[:, x] = white_value
            else:
                if width == 1:
                    image_processed[x] = white_value
    return image_processed

def is_empty_image(image):
    if len(image.shape) == 3:
        image = convert_to_gray(image)
    return np.all(image == 255)

def make_mask_empty_image(image):
    if len(image.shape) == 3:  
        image = convert_to_gray(image)
    
    h_line = group_horizontal_lines(find_horizontal_black_lines(image))
    
    mask_empty_image = np.zeros(image.shape[0]) 
    
    # Добавляем граничные значения
    all_boundaries = [0] + h_line + [image.shape[0]]
    
    for i in range(len(all_boundaries) - 1):  
        start_interval = all_boundaries[i]
        stop_interval = all_boundaries[i+1]
        
        # Пропускаем нулевые интервалы
        if start_interval == stop_interval:
            continue
            
        interval_image = image[start_interval:stop_interval, :]
        
        interval_cleaned = delete_black_lines(interval_image)
        
        if is_empty_image(interval_cleaned):
            mask_empty_image[start_interval:stop_interval] = 1
    
    return mask_empty_image

def make_mask_empty_image_v2(image):
    if len(image.shape) == 3:  
        image = convert_to_gray(image)
    
    image_split = split_image_by_horizontal_lines(image)
    
    mask_empty_image = np.zeros(image.shape[0])

    start_md = 0
    for image in image_split:
        h = image.shape[0]
        clinst_images = delete_black_lines(image)
        empty = is_empty_image(clinst_images)
        end_md = start_md + h
        mask_empty_image[start_md:end_md] = empty
        start_md = end_md
    return mask_empty_image

def make_mask_carbonate(image_litology):
    if len(image_litology.shape) == 3:
        image_litology = convert_to_gray(image_litology)
    
    h_line = find_horizontal_black_lines(image_litology)
    mask_carbonate = np.zeros(image_litology.shape[0])

    for i in range(len(h_line) - 1): 
        start_interval = h_line[i]
        stop_interval = h_line[i+1]
        

        interval = image_litology[start_interval:stop_interval]
        
        v_lines = group_vertical_lines(find_vertical_black_lines(interval, height_threshold=0.95))
        
        if len(v_lines) > 1: 
            mask_carbonate[start_interval:stop_interval] = 1
    
    return mask_carbonate

def make_intervals_by_array(md_array, lithology_array):
    md_start_list = [md_array[0]]
    md_stop_list = []
    lithology_list = []

    for i in range(len(md_array)-1):
        if lithology_array[i] != lithology_array[i+1]:
            md_stop_list.append(md_array[i])
            md_start_list.append(md_array[i])
            lithology_list.append(lithology_array[i])
    
    md_stop_list.append(md_array[-1])
    lithology_list.append(lithology_array[-1])

    data = {"md_start": md_start_list,
            "md_stop": md_stop_list,
            "lithology": lithology_list}
    return data

def find_horizontal_black_lines(image, width_threshold=0.9, black_threshold=30):
    """
    Находит горизонтальные черные линии, занимающие более указанного процента ширины
    
    Args:
        image: входное изображение (цветное или черно-белое)
        width_threshold: минимальная доля ширины (0.9 = 90%)
        black_threshold: порог для определения черного цвета (0-255)
    
    Returns:
        list: список координат y, где находятся линии
    """
    # Конвертируем в черно-белое если нужно
    image_gray = convert_to_gray(image)
    
    height, width = image_gray.shape
    min_line_width = int(width * width_threshold)
    
    line_positions = []
    
    # Проходим по каждой строке изображения
    for y in range(height):
        # Считаем количество черных пикселей в строке
        black_pixels = np.sum(image_gray[y, :] <= black_threshold)
        
        # Если черных пикселей больше порога - это линия
        if black_pixels >= min_line_width:
            line_positions.append(y)
    
    return line_positions

def group_horizontal_lines(line_positions, max_gap=1):
    """
    Группирует близкие линии вместе
    """
    if not line_positions:
        return []
    
    line_positions.sort()
    groups = []
    current_group = [line_positions[0]]
    
    for pos in line_positions[1:]:
        if pos - current_group[-1] <= max_gap:
            current_group.append(pos)
        else:
            groups.append(current_group)
            current_group = [pos]
    
    groups.append(current_group)
    return [np.mean(group).astype(int) for group in groups]

def split_image_by_horizontal_lines(image, min_segment = 1, black_threshold=30, width_threshold = 0.9):

    # Находим линии
    line_positions = find_horizontal_black_lines(image, black_threshold = black_threshold, width_threshold=width_threshold)
    
    if not line_positions:
        print("Черные линии не найдены")
        return [image]
    
    # Группируем близкие линии
    grouped_lines = group_horizontal_lines(line_positions)
    
    # Добавляем границы изображения
    split_points = [0] + grouped_lines + [image.shape[0]]
    
    # Разделяем изображение на части
    segments = []
    for i in range(len(split_points) - 1):
        start_y = split_points[i]
        end_y = split_points[i + 1]
        
        if end_y - start_y > min_segment:
            segment = image[start_y:end_y, :]
            segments.append(segment)
    
    return segments

def visualize_horizontal_lines(image, name = "lines_horizontal_visualization.tif", width_threshold = 0.9, black_threshold = 10):
    """
    Визуализирует найденные линии на изображении
    """
    # Создаем копию для визуализации
    vis_image = image.copy()
    if len(vis_image.shape) == 2:
        vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
    
    # Находим линии
    line_positions = find_horizontal_black_lines(image, width_threshold = width_threshold, black_threshold=black_threshold)
    grouped_lines = group_horizontal_lines(line_positions)
    
    # Рисуем линии красным цветом
    for y in grouped_lines:
        cv2.line(vis_image, (0, y), (image.shape[1], y), (0, 0, 255), 2)
    
    # Сохраняем результат
    cv2.imwrite(f'{name}', vis_image)
    #print(f"Визуализация сохранена в '{name}'.tif'")
    return vis_image

def find_vertical_black_lines(image, height_threshold=0.9, black_threshold=30):
    """
    Находит вертикальные черные линии, занимающие более указанного процента высоты
    
    Args:
        image: входное изображение (цветное или черно-белое)
        height_threshold: минимальная доля высоты (0.9 = 90%)
        black_threshold: порог для определения черного цвета (0-255)
    
    Returns:
        list: список координат x, где находятся линии
    """
    # Конвертируем в черно-белое если нужно
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    height, width = gray.shape
    min_line_height = int(height * height_threshold)
    
    line_positions = []
    
    # Проходим по каждому столбцу изображения
    for x in range(width):
        # Считаем количество черных пикселей в столбце
        black_pixels = np.sum(gray[:, x] <= black_threshold)
        
        # Если черных пикселей больше порога - это линия
        if black_pixels >= min_line_height:
            line_positions.append(x)
    
    return line_positions

def group_vertical_lines(line_positions, max_gap=1):
    """
    Группирует близкие вертикальные линии вместе
    """
    if not line_positions:
        return []
    
    line_positions.sort()
    groups = []
    current_group = [line_positions[0]]
    
    for pos in line_positions[1:]:
        if pos - current_group[-1] <= max_gap:
            current_group.append(pos)
        else:
            groups.append(current_group)
            current_group = [pos]
    
    groups.append(current_group)
    return [np.mean(group).astype(int) for group in groups]

def split_image_by_vertical_lines(image, min_segment = 1, black_threshold=30, height_threshold=0.9):
    """
    Основная функция для разделения изображения по вертикальным линиям
    """
    # Находим линии
    line_positions = find_vertical_black_lines(image, black_threshold = black_threshold, height_threshold = height_threshold)
    
    if not line_positions:
        print("Вертикальные черные линии не найдены")
        return [image]
    
    # Группируем близкие линии
    grouped_lines = group_vertical_lines(line_positions)
    
    # Добавляем границы изображения
    split_points = [0] + grouped_lines + [image.shape[1]]
    
    # Разделяем изображение на части
    segments = []
    for i in range(len(split_points) - 1):
        start_x = split_points[i]
        end_x = split_points[i + 1]
        
        # Пропускаем слишком маленькие сегменты (меньше 10 пикселей)
        if end_x - start_x > min_segment:
            segment = image[:, start_x:end_x]
            segments.append(segment)
    
    return segments

def visualize_vertical_lines(image, name = "vertical_lines_visualization.tif"):
    """
    Визуализирует найденные вертикальные линии на изображении
    """
    # Создаем копию для визуализации
    vis_image = image.copy()
    if len(vis_image.shape) == 2:
        vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
    
    # Находим линии
    line_positions = find_vertical_black_lines(image)
    grouped_lines = group_vertical_lines(line_positions)
    
    # Рисуем линии зеленым цветом
    for x in grouped_lines:
        cv2.line(vis_image, (x, 0), (x, image.shape[0]), (0, 0, 255), 2)
    
    # Сохраняем результат
    cv2.imwrite(name, vis_image)
    #print(f"Визуализация вертикальных линий сохранена в '{name}'")
    return vis_image

def visualize_grid_advanced(image, name="grid_advanced_visualization.tif", line_thickness=1):
    """
    Расширенная визуализация сетки с разными цветами и толщиной линий
    """
    # Создаем копию для визуализации
    vis_image = image.copy()
    if len(vis_image.shape) == 2:
        vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
    
    # Находим линии
    horizontal_lines = find_horizontal_black_lines(image)
    horizontal_groups = group_horizontal_lines(horizontal_lines)
    vertical_lines = find_vertical_black_lines(image)
    vertical_groups = group_vertical_lines(vertical_lines)
    
    # Цвета для разных типов линий
    colors = {
        'horizontal': (0, 0, 255),    # Красный
        'vertical': (0, 255, 0),      # Зеленый
        'intersection': (255, 0, 0)   # Синий
    }
    
    print(f"обнаружено вертикальных линий: {len(vertical_groups)}")
    print(f"обнаружено горизонтальных линий: {len(horizontal_groups)}")

    # Рисуем горизонтальные линии
    for y in horizontal_groups:
        cv2.line(vis_image, (0, y), (image.shape[1], y), colors['horizontal'], line_thickness)
    
    # Рисуем вертикальные линии
    for x in vertical_groups:
        cv2.line(vis_image, (x, 0), (x, image.shape[0]), colors['vertical'], line_thickness)
    
    # Сохраняем результат
    cv2.imwrite(name, vis_image)
    return vis_image