This project is C# implementation of [huggingface/transformers](https://github.com/huggingface/transformers), and it has implemented the model **wav2vec2** currently.

### Basic Usage

#### Show file download progress bar
``` C#
Environment.SetEnvironmentVariable("SHOW_DOWNLOAD_PROGRESS_BAR", "1");
```

#### Show state dict report
``` C#
Environment.SetEnvironmentVariable("SHOW_STATE_DICT_REPORT‌", "1");
```

### Usage Example
The [OpenPronounceSharp](https://github.com/victor-wiki/OpenPronounceSharp) uses **wav2vec2** to compare voice with the EdgeTTS voice and then give a score and details about pronouncication.
