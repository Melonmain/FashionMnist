import sys
import os
import jax
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

NUMBER_OF_CATEGORIES = 10
CORRECT_FOLDER = "corrected"

def load_image(file_path: str, dim1, dim2) -> np.ndarray:
    if not os.path.exists(file_path):
        return
    img = Image.open(file_path)
    img = img.resize((dim1, dim2))
    img_array = np.array(img, dtype=np.float32)
    return img_array

def save_image(filepath: str, content: np.ndarray):
    corrected_img = Image.fromarray(content.astype(np.uint8))
    corrected_img.save(filepath)

def correct_stripe(input_folder: str, output_folder: str, dim1: int, dim2: int):
    for file in os.scandir(input_folder):
        if file.name.endswith(".png"):
            img_array = load_image(file.path, dim1, dim2)
            # check if the image has a stripe and correct
            for i in range(1, img_array.shape[1] - 1):
                if img_array[i,0] > 0.9:
                    for x in range(img_array.shape[1]):
                        if x == 0:
                            img_array[i,x] = (img_array[i+1,x] + img_array[i-1,x])/2
                        else:
                            img_array[i,x] = (img_array[i+1,x] + img_array[i-1,x] + img_array[i, x-1])/3
            output_path = os.path.join(output_folder, file.name)
            save_image(output_path, img_array)

def correct_number_sampels(folder: str, dim1: int, dim2: int) -> np.ndarray:
    samples = np.zeros((NUMBER_OF_CATEGORIES))
    for file in os.scandir(folder):
        if file.name.endswith(".png"):
            sample_num: int = int(file.name.split("-")[0])
            samples[sample_num] += 1

    mean_samples = samples.mean()
    add_samples = samples < mean_samples
    print(add_samples)
    generate_samples = []
    for (i, x) in enumerate(add_samples):
        if x:
            generate_samples.append(i)

    # mirrow images
    for file in os.scandir(folder):
        if file.name.endswith(".png"):
            sample_num: int = int(file.name.split("-")[0])
            if sample_num in generate_samples:
                img = load_image(file.path, dim1, dim2)
                img_reversed = np.fliplr(img)
                save_image(os.path.join(folder, file.name.split(".")[0] + "_rev.png"), img_reversed)
                samples[sample_num] += 1
    print(samples)
    return samples


def correct_data(input_folder: str, dim1: int, dim2: int) -> np.ndarray:
    if not os.path.exists(CORRECT_FOLDER):
            os.makedirs(CORRECT_FOLDER)
    else:
        for file in os.scandir(CORRECT_FOLDER):
            os.remove(file.path)
    correct_stripe(input_folder, CORRECT_FOLDER, dim1, dim2)
    return correct_number_sampels(CORRECT_FOLDER, dim1, dim2)


def convert_data(
    folder: str, dim1: int, dim2: int, dim3: int, samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    test_sample_count = (samples // 5).astype(int)
    test_count = int(test_sample_count.sum())
    training_count = int(samples.sum()) - test_count

    test_data = np.empty((test_count, dim1, dim2, dim3), dtype=np.uint8)
    test_solution = np.zeros((test_count, NUMBER_OF_CATEGORIES), dtype=np.uint8)

    training_data = np.empty((training_count, dim1, dim2, dim3), dtype=np.uint8)
    training_solution = np.zeros((training_count, NUMBER_OF_CATEGORIES), dtype=np.uint8)

    test_index = 0
    training_index = 0

    for file in os.scandir(folder):
        if not file.name.endswith(".png"):
            continue

        sample_num = int(file.name.split("-")[0])
        img = load_image(file.path, dim1, dim2).reshape((dim1, dim2, dim3))

        if test_sample_count[sample_num] > 0:
            test_sample_count[sample_num] -= 1
            test_data[test_index] = img
            test_solution[test_index, sample_num] = 1
            test_index += 1
        else:
            training_data[training_index] = img
            training_solution[training_index, sample_num] = 1
            training_index += 1

    return test_data, training_data, test_solution, training_solution

def main():
    print("Hello from ai!")
    if len(sys.argv) != 7:
        print("Usage: uv run convert_data.py <input_file> <dimension> <dimension> <dimension> <output_file> <0|1 is data correct>")
        sys.exit(1)

    if sys.argv[6] == "0":
        samples = correct_data(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        testd, traind, testl, trainl = convert_data(CORRECT_FOLDER, int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), samples)
        np.savez(sys.argv[5], testd=testd, traind=traind, testl=testl, trainl=trainl)
    elif sys.argv[6] == "1":
        pass

if __name__ == "__main__":
    main()
