import os

train_path = "dataset/archive/imgs/train"
images_to_keep = 60   # change this number if you want more or fewer

for folder in os.listdir(train_path):
    folder_path = os.path.join(train_path, folder)

    if not os.path.isdir(folder_path):
        continue

    images = os.listdir(folder_path)
    images.sort()   # keeps first images in order

    # images to delete
    images_to_delete = images[images_to_keep:]

    for img in images_to_delete:
        os.remove(os.path.join(folder_path, img))

    print(f"{folder}: kept {min(len(images), images_to_keep)} images")

print("Dataset reduced successfully")
