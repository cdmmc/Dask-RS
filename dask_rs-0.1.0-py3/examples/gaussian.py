image = np.asarray(array)
filtered = ndi.gaussian_filter(image, 1.2, radius=[2, 3], mode="reflect")
result = np.asarray(filtered)
