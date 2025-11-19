from funcs import *
import matplotlib.pyplot as plt
import os

folder_files = "5A"

name_file = "5А101"
path_image = f"{folder_files}/{name_file}.png"

shift_top_interval = 0
start_md = 3800
step_md = 4

image = read_png_opencv(path_image)
image_data = get_data_image(image)

visualize_vertical_lines(image_data, "data.tif")

image_data_split_v = split_image_by_vertical_lines(image_data)
print(len(image_data_split_v))

md_image = image_data_split_v[4]
litology_image = image_data_split_v[12]
colectors_image = image_data_split_v[13]
uds_image = image_data_split_v[10]

border_md = group_horizontal_lines(find_horizontal_black_lines(md_image))

start_md_index = border_md[shift_top_interval]

md_image = md_image[start_md_index:]
litology_image = litology_image[start_md_index:]
colectors_image = colectors_image[start_md_index:]

# for i, image  in enumerate(split_image_by_horizontal_lines(uds_image)):
#     image = delete_black_lines(image)
#     empty = is_empty_image(image)
#     visualize_grid_advanced(image, name=f"USD_new/{i}_{empty}.tif")

# for i, image  in enumerate(split_image_by_horizontal_lines(colectors_image)):
#     image = delete_black_lines(image)
#     empty = is_empty_image(image)
#     print(empty)
#     # visualize_grid_advanced(image, name=f"colectors/{i}_{empty}.tif")

visualize_horizontal_lines(md_image, name = "md_image_h.tif")
visualize_horizontal_lines(litology_image, name = "litology_image_h.tif")
visualize_horizontal_lines(colectors_image, name = "colectors_image_h.tif")
visualize_horizontal_lines(uds_image, name = "uds_image_h.tif")

hight_image, _ = convert_to_gray(md_image).shape
md_array = make_md_array(md_image, start_md, step_md)
print(f"start {md_array[0]} - stop {md_array[-1]}")

ubs_empty_mask = make_mask_empty_image_v2(uds_image)
colectors_empty_mask = make_mask_empty_image_v2(colectors_image)
carbonate_mask = make_mask_carbonate(litology_image)

lithology = np.ones(hight_image)
lithology[carbonate_mask == 1] = 2
lithology[colectors_empty_mask == 0] = 0

data_output = make_intervals_by_array(md_array, lithology)

plt.plot(lithology, md_array)
plt.show()

df = pd.DataFrame(data_output)
df.to_excel(f"5A_rezult/{name_file}.xlsx", index=False)

# data = {"md_array":md_array,
#         "ubs_empty_mask":ubs_empty_mask,
#         "colectors_empty_mask":colectors_empty_mask,
#         "carbonate_mask": carbonate_mask,
#         "lithology": lithology
# }   

# df = pd.DataFrame(data)
# df.to_excel(f"4A071_exp_lithology_proverka.xlsx", index=False)