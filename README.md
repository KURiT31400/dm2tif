# DM4 → TIF Converter & Image Processing Tool

A Streamlit app that converts Gatan DigitalMicrograph `.dm3` / `.dm4` files into unprocessed TIFs
(original intensity values and bit depth preserved), and produces display images with contrast/brightness
adjustment, ROI cropping and a scale bar. The UI can be switched between Japanese and English.

## Features
- **Preview**: browse many files at once. TEM / STEM / diffraction / spectrum / spectrum image / auxiliary images
  (drift reference, cross-correlation) are detected automatically; stacks can be stepped through with a slider.
- **① Convert**: dm4/dm3 → raw TIF. Pixel size, intensity calibration and acquisition conditions are embedded in the TIF
  and also saved to a `.json` file with all tags. Spectra are saved as CSV.
- **② Image processing**: contrast/brightness, ROI drawn on the image, scale bar (value, unit, thickness, font, margin, position, color),
  8/16-bit output, batch application to many TIFs. The original TIF is never modified.

## Online version (Streamlit Community Cloud)
1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io → *Create app* → select the repository, set **Main file path** to `dm4_tif_tool.py`, and deploy.
3. When running online, the app automatically switches to upload → download (zip) mode.
   The upload limit is `maxUploadSize` (MB) in `.streamlit/config.toml`. The free tier has about 1 GB of RAM,
   so load large stacks a few at a time.

## Run locally (folder browsing, output-folder selection and the 📁 Browse button are available)
```
pip install -r requirements.txt
streamlit run dm4_tif_tool.py
```
Force a mode with the environment variable `DM4_ONLINE=1` (upload/download mode) or `DM4_ONLINE=0` (local mode).

## Notes
- Files uploaded to the online version pass through an external server. Use only data that may be shared, or run the app locally.
- Processed TIFs are for display. Use the unprocessed TIFs for quantitative analysis
  (calibrated intensity = (raw − intensity_origin) × intensity_scale).
