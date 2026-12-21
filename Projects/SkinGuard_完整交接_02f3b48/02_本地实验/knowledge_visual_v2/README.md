# 图像可见对照卡 v2

18 条对照卡保留原 ID 和 cases，覆盖 title、keywords、compare、question。内容只要求对照当前目标图及参考图的可见结构，无法分辨时应标明；图像特征互相重叠，不构成诊断。原病种表及其检索逻辑为外部依赖，未纳入此目录，不能将原病种文本视作已完成可见性清理。原 lookup.py 的 Guide 从其自身目录读取数据，需要调用方显式装配本文件，原脚本不能直接指定目录。

来源映射：G01、G14、G17 参考 https://dermnetnz.org/cme/dermoscopy-course/dermoscopy-of-melanoma 和 https://dermnetnz.org/cme/dermoscopy-course/dermoscopy-of-benign-melanocytic-lesions ；G04 参考 https://dermnetnz.org/cme/dermoscopy-course/dermoscopy-of-seborrhoeic-keratosis ；G02、G07、G09、G18 的可见形态参考 https://dermnetnz.org/cme/dermoscopy-course/first-step-algorithm 。其余卡为图像描述维度，不声称单项特征对应病名。皮肤镜特征仅在对应成像条件和清晰度满足时可见。
