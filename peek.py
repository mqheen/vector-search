import h5py

f = h5py.File("glove-100-angular.hdf5", "r")
print(list(f.keys()))
print("train:", f["train"].shape)
print("test:", f["test"].shape)