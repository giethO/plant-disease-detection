import os

dataset_path = "dataset"

classes = os.listdir(dataset_path)

print("Number of classes:", len(classes))
print("\nClasses and number of images:")

for class_name in classes:
    folder_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(folder_path):
        images = os.listdir(folder_path)
        print(class_name, ":", len(images), "images")