from funcs import *

def litology_interpitetion(lit_image, border_lit_image, md_image, md_start, md_step = 4):

    md_aray = make_md_array(md_image, md_start, md_step)

#     hight = md_image.shape[0]
#     md_aray = np.arange(md_start, hight, 100)

 
    lit_list = []
    md_start_interval_list = []

    border_lit_index_horizontal_line = group_horizontal_lines(find_horizontal_black_lines(border_lit_image, black_threshold=250))
    start_index_lit_interval = 0
    for i in np.arange(len(border_lit_index_horizontal_line)):
        stop_index_interval = border_lit_index_horizontal_line[i]
        curent_interval_lit_image = lit_image[start_index_lit_interval:stop_index_interval]
        lithology = litology_intepritetions_for_interval(curent_interval_lit_image)
        md_start_interval_list.append(md_aray[start_index_lit_interval])
        lit_list.append(lithology)
        start_index_lit_interval = stop_index_interval    
    return md_start_interval_list, lit_list

def litology_intepritetions_for_interval(image_lit_interval):
    horizont_segments = split_image_by_horizontal_lines(image_lit_interval, black_threshold=10)
    vertical_segmnt = split_image_by_vertical_lines(image_lit_interval, black_threshold=10)
    if len(horizont_segments) > 1 or len(vertical_segmnt) > 1:
        for segment in horizont_segments:
            if len(split_image_by_vertical_lines(segment, black_threshold=10, height_threshold = 0.9)) <= 1:
                return 1
        return 2
    else: 
        return 0


folder_files = "5A"
name_file = "4A144_aksh_sv_2"
path_image = f"{folder_files}/{name_file}.TIF"

shift_top_interval = 0
start_md = 3920
step_md = 4

image_main = read_tiff_opencv(path_image)
image_main_gray = convert_to_gray(image_main)
image_main_horizont_segments = split_image_by_horizontal_lines(image_main_gray, black_threshold=10, width_threshold=0.98)
visualize_horizontal_lines(image_main_gray, name="main_horizont_line.tif", black_threshold=10, width_threshold=0.98)

data_image = get_data_image(image_main, black_threshold=10, width_threshold=0.98)

data_image = np.vstack(image_main_horizont_segments[8:10])

visualize_horizontal_lines(data_image, name="data_horizont_line.tif", black_threshold=10, width_threshold=0.98)

data_image_vertical_segments = split_image_by_vertical_lines(data_image)

md_image = data_image_vertical_segments[0]
lit_image = data_image_vertical_segments[2]
border_lit_image = data_image_vertical_segments[4]

border_md = group_horizontal_lines(find_horizontal_black_lines(md_image))
start_md_index = border_md[shift_top_interval]

md_image = md_image[start_md_index:]
lit_image = lit_image[start_md_index:]
border_lit_image = border_lit_image[start_md_index:]

visualize_horizontal_lines(md_image, name="md_horizontal_line.tif")
visualize_horizontal_lines(lit_image, name="lit_horizontal_line.tif")
visualize_horizontal_lines(border_lit_image, name="border_lit_horizontal_line.tif")

hight = np.shape(md_image)[0]
step_pix = 4/100

md_start, lit = litology_interpitetion(lit_image, border_lit_image, md_image, start_md, md_step=step_md)# _md_array = np.arange(0, hight, step_pix))
md_stop = np.empty_like(md_start)
md_stop[:-1] = md_start[1:]

data = {"md_start": md_start,
        "md_stop": md_stop,  
        "lithology": lit}
df = pd.DataFrame(data)
df.to_excel(f"5A_rezult/{name_file}_lit.xlsx", index=False)