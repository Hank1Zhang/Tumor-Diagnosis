import os
import re
import cv2
import numpy as np
import pandas as pd
from skimage import measure, morphology, feature
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from radiomics import featureextractor
import SimpleITK as sitk
from PIL import Image
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

class FeatureExtractor:
    def __init__(self, data_list: list, output_csv: str = 'features.csv', logger:logging.Logger = None):
        self.logger = logger if logger else logging.getLogger(__name__)
        self.DILATION_SIZE = 5  # Peri 区域的膨胀大小（像素）
        """配置 Radiomics 提取器"""
        settings = {
            'binWidth': 8,
            'interpolator': 'sitkBSpline',
            'resampledPixelSpacing': None,
            'force2D': True,
            'enableCExtensions': True
        }
        self.extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
        self.extractor.disableAllFeatures()
        self.extractor.enableFeatureClassByName('glrlm')
        self.extractor.enableFeatureClassByName('glszm')
        self.extractor.enableFeatureClassByName('ngtdm')
        self.extractor.enableFeatureClassByName('glcm')
        self.extractor.enableFeatureClassByName('firstorder')
        self.extractor.enableFeatureClassByName('shape2D')
        # self.extractor.enableFeatureClassByName('graycoprops')
        # self.extractor.enableFeatureClassByName('haralick')
        self.csv_path = output_csv

        csv_dir = os.path.dirname(self.csv_path)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)

        if not os.path.exists(self.csv_path):
            self.extract_features_from_folder(data_list)
        

    def __get_peri_mask(self, mask):
        """生成膨胀后的 Peri 掩码"""
        selem = morphology.disk(self.DILATION_SIZE)
        dilated_mask = morphology.binary_dilation(mask > 0, selem)
        peri_mask = dilated_mask & (~(mask > 0))
        peri_mask = peri_mask.astype(np.uint8) * 255
        peri_mask[peri_mask == 255] = 1
        return peri_mask
    
    def __initialize_picture(self, img:Image.Image, mask:Image.Image):
        """初始化图片和掩码"""
        img = np.array(img)
        mask = np.array(mask)
        _, mask = cv2.threshold(mask, 128, 1, cv2.THRESH_BINARY)
        return img, mask
    
    def __extract_shape_features(self, mask):
        """提取形状特征"""
        properties = measure.regionprops(mask)
        if len(properties) == 0:
            return {}
        prop = properties[0]
        features = {
            'orientation': prop.orientation,
            'eccentricity': prop.eccentricity,
            'extent': prop.extent,
            'solidity': prop.solidity,
            'area': prop.area,
            'perimeter': prop.perimeter,
            'equivalent_diameter': prop.equivalent_diameter,
            'major_axis_length': prop.major_axis_length,
            'minor_axis_length': prop.minor_axis_length,
            'perimeter_area_ratio': prop.perimeter / prop.area if prop.area != 0 else 0,
            'compactness': 4 * np.pi * prop.area / (prop.perimeter ** 2) if prop.perimeter != 0 else 0,
            'convex_area': prop.convex_area,
            'filled_area': prop.filled_area,
            'aspect_ratio': prop.major_axis_length / prop.minor_axis_length if prop.minor_axis_length != 0 else 0,
            'solidity_2': 1 - (prop.convex_area - prop.area) / prop.convex_area if prop.convex_area != 0 else 0,
            'curvature': np.sum(np.gradient(np.gradient(mask))) if mask.size > 0 else 0,  # 新增
            'boundary_complexity': np.sum(np.abs(np.gradient(mask))) / mask.size if mask.size > 0 else 0  # 新增
        }
        return features

    def __extract_intensity_features(self, image, mask):
        """提取强度特征，处理空掩码情况"""
        pixels = image[mask > 0]
        if pixels.size == 0:
            return {key: np.nan for key in
                    ['Mean', 'Variance', 'Max', 'Min', 'Median', 'Energy', 'Entropy', 'Skewness', 'Kurtosis',
                    'SampleEntropy']}

        features = {
            'Mean': np.mean(pixels),
            'Variance': np.var(pixels),
            'Max': np.max(pixels),
            'Min': np.min(pixels),
            'Median': np.median(pixels),
            'Energy': np.sum(pixels ** 2),
            'Entropy': -np.sum((pixels / 255) * np.log2((pixels / 255) + 1e-6)),
            'Skewness': np.mean((pixels - np.mean(pixels)) ** 3) / (np.std(pixels) ** 3) if np.std(pixels) != 0 else 0,
            'Kurtosis': np.mean((pixels - np.mean(pixels)) ** 4) / (np.std(pixels) ** 4) if np.std(pixels) != 0 else 0,
            'SampleEntropy': -np.sum(np.log(pixels + 1e-6)) if pixels.size > 0 else 0,  # 新增
            'MeanGradient': np.mean(np.gradient(pixels)) if pixels.size > 0 else 0  # 新增
        }
        return features

    def __extract_radiomics_features(self, image, mask):
        """提取 Radiomics 特征"""
        sitk_image = sitk.GetImageFromArray(image)
        sitk_mask = sitk.GetImageFromArray(mask)
        try:
            result = self.extractor.execute(sitk_image, sitk_mask)
            return {key: value for key, value in result.items() if isinstance(value, (int, float))}
        except Exception as e:
            self.logger.error(f"提取 Radiomics 特征失败: {e}")
            return {}
    
    def __enhanced_features(self, features):
        """增强特征"""
        try:
            # 加权组合特征
            features['Solidity_Eccentricity'] = features.get('Intra_solidity', 0) * features.get('Intra_eccentricity', 0)
            features['Energy_Busyness'] = features.get('Intra_original_firstorder_Energy', 0) * \
                                        features.get('Intra_original_ngtdm_Busyness', 0)
            features['Diameter_Eccentricity'] = features.get('Intra_equivalent_diameter', 0) * \
                                                features.get('Intra_eccentricity', 0)
            features['Area_Perimeter_Ratio'] = features.get('Intra_area', 0) / features.get('Intra_perimeter', 1)  # 新增
            features['Shape_Compactness'] = features.get('Intra_compactness', 0) * features.get('Intra_area', 0)  # 新增
            features['Intensity_Energy'] = features.get('Intra_Intensity_Energy', 0) * features.get('Peri_Intensity_Energy',
                                                                                                    0)  # 新增
            features['Total_Energy'] = features.get('Intra_original_firstorder_TotalEnergy', 0) + features.get(
                'Peri_original_firstorder_TotalEnergy', 0)  # 新增
            features['Perimeter_Extent'] = features.get('Intra_perimeter', 0) * features.get('Intra_extent', 0)  # 新增
            features['Intensity_Skewness'] = features.get('Intra_Intensity_Skewness', 0) * features.get(
                'Peri_Intensity_Skewness', 0)  # 新增
        except KeyError:
            pass
        return features
        
    def extract_features(self, img:Image.Image, mask:Image.Image):
        """提取所有特征"""
        try:
            image, mask = self.__initialize_picture(img, mask)
        except Exception as e:
            self.logger.error(e)
            return None

        peri_mask = self.__get_peri_mask(mask)

        if np.all(mask == 0) or np.all(peri_mask == 0):
            return None

        intra_features = self.__extract_shape_features(mask)
        intra_intensity = self.__extract_intensity_features(image, mask)
        intra_radiomics = self.__extract_radiomics_features(image, mask)

        peri_features = self.__extract_shape_features(peri_mask)
        peri_intensity = self.__extract_intensity_features(image, peri_mask)
        peri_radiomics = self.__extract_radiomics_features(image, peri_mask)

        all_features = {}
        for k, v in intra_features.items():
            all_features[f'Intra_{k}'] = v
        for k, v in intra_intensity.items():
            all_features[f'Intra_Intensity_{k}'] = v
        for k, v in intra_radiomics.items():
            all_features[f'Intra_{k}'] = v
        for k, v in peri_features.items():
            all_features[f'Peri_{k}'] = v
        for k, v in peri_intensity.items():
            all_features[f'Peri_Intensity_{k}'] = v
        for k, v in peri_radiomics.items():
            all_features[f'Peri_{k}'] = v

        # 增强特征
        enhanced = self.__enhanced_features(all_features)
        return enhanced
    
    def extract_features_from_folder(self, data_list: list):
        """从文件夹中提取所有图片的特征并保存到 CSV 文件中"""
        all_features = []
        for img_path, mask_path, _ in data_list:
            try:
                img = Image.open(img_path).convert('L')
                mask = Image.open(mask_path).convert('L')
                features = self.extract_features(img, mask)
                if features is not None:
                    features['img_path'] = img_path  # 添加 img_path 列
                    all_features.append(features)
            except Exception as e:
                self.logger.error(f"Error processing {img_path}: {e}")
                continue

        if not all_features:
            self.logger.warning("未提取到任何特征")
            return

        # 转换为 DataFrame
        df = pd.DataFrame(all_features)

        # 处理空值，将 NaN 替换为 0
        df.fillna(0, inplace=True)

        # 排除 'img_path' 列
        feature_columns = df.columns.difference(['img_path'])

        # 1. 标准化：均值为0，方差为1
        standard_scaler = StandardScaler()
        standardized_features = standard_scaler.fit_transform(df[feature_columns])

        # 2. 归一化：将标准化后的数据压缩到 [0, 1] 区间
        minmax_scaler = MinMaxScaler()
        normalized_features = minmax_scaler.fit_transform(standardized_features)

        # 将处理后的数据赋值回 DataFrame
        df[feature_columns] = normalized_features

        # 保存到 CSV 文件
        df.to_csv(self.csv_path, index=False)
        self.logger.info(f"特征提取完成，已保存到 {self.csv_path}")

    def get_feature_by_path(self, img_path: str):
        """根据图片路径读取csv文件并返回剔除 img_path 后按列名排序的特征列表"""
        df = pd.read_csv(self.csv_path)
        img_name = os.path.basename(img_path)
        feature_row = df[df['img_path'].str.contains(img_name, regex=False)]
        if not feature_row.empty:
            feature_dict = feature_row.iloc[0].to_dict()
            feature_dict.pop('img_path', None)  # 移除 img_path
            sorted_features = [value for key, value in sorted(feature_dict.items())]  # 按列名排序并返回值列表
            return sorted_features
        else:
            self.logger.warning(f"未找到图片 {img_name} 的特征")
            return []
