import os
import cv2
import numpy as np
from skimage.measure import find_contours
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial import procrustes
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report

class MethodBShapePCA:
    def __init__(self,
                 dataset_path,
                 num_points=65,
                 num_pca_components=20,
                 max_clusters=10,
                 random_state=42):
        self.dataset_path = dataset_path
        self.num_points = num_points
        self.num_pca_components = num_pca_components
        self.max_clusters = max_clusters
        self.random_state = random_state


        self.model = RandomForestClassifier(
            class_weight='balanced',
            random_state=self.random_state
        )
        self.smote = SMOTE(random_state=self.random_state)


        self.pca_features = None
        self.labels = None
        self.aligned_shapes = None
        self.cluster_labels = None


    def _load_mask(self, path):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        contours = find_contours(mask, 0.5)
        if not contours:
            return None

        return max(contours, key=lambda x: x.shape[0]).astype(np.float32)

    def _resample_contour(self, contour):
        idx = np.linspace(0, len(contour)-1, self.num_points).astype(int)
        pts = contour[idx]
        pts -= pts.mean(axis=0)
        return pts

    def _align_principal(self, shape):
        pca = PCA(n_components=2).fit(shape)
        comps = pca.components_

        if comps[0,0] < 0:
            comps *= -1
        rot = comps.T
        aligned = shape @ rot
        aligned -= aligned.mean(axis=0)
        return aligned

    def _proto_procrustes(self, reference, source):

        _, aligned, _ = procrustes(reference, source)

        aligned_pca = self._align_principal(aligned)

        if np.cov(aligned_pca.T)[1,1] > np.cov(aligned.T)[1,1]:
            aligned_pca[:,1] *= -1
        return aligned_pca.flatten()

    def _load_all_shapes(self):
        shapes = []
        labels = []
        for category in ['benign','malignant']:
            class_dir = os.path.join(self.dataset_path, category)
            if not os.path.isdir(class_dir):
                continue
            for fn in os.listdir(class_dir):
                if not fn.endswith('_mask.png'):
                    continue
                path = os.path.join(class_dir, fn)
                cnt = self._load_mask(path)
                if cnt is None:
                    continue
                res = self._resample_contour(cnt)
                shapes.append(res)
                labels.append(0 if category=='benign' else 1)
        return np.array(shapes), np.array(labels)

    def _cluster_shapes(self, aligned):

        flat = aligned.reshape(len(aligned), -1)
        dist = pdist(flat, lambda u,v: np.linalg.norm(u-v))
        Z = linkage(dist, method='ward')

        variances = []
        for k in range(2, self.max_clusters+1):
            lbl = fcluster(Z, k, criterion='maxclust')
            cents = [flat[lbl==i].mean(axis=0) for i in range(1, k+1)]
            dists = [np.linalg.norm(c1-c2)
                     for i,c1 in enumerate(cents)
                     for j,c2 in enumerate(cents) if i<j]
            variances.append(np.var(dists))
        opt_k = np.argmax(variances) + 2
        clusters = fcluster(Z, opt_k, criterion='maxclust')
        return clusters

    def _calculate_pca_features(self, aligned, clusters, labels):
        feats = []
        labs = []
        for c in np.unique(clusters):
            idx = np.where(clusters==c)[0]
            if len(idx)==0:
                continue
            flat = aligned[idx].reshape(len(idx), -1)
            pca = PCA(n_components=self.num_pca_components)
            pca.fit(flat)
            proj = pca.transform(flat)
            feats.append(proj)
            labs.append(labels[idx])
        X = np.vstack(feats)
        y = np.hstack(labs)
        return X, y


    def preprocess_and_extract_features(self):

        shapes, labels = self._load_all_shapes()
        if len(shapes)==0:
            raise RuntimeError("No shapes loaded from masks.")

        ref = shapes[0]
        aligned = np.array([self._proto_procrustes(ref, s) for s in shapes])
        self.aligned_shapes = aligned.reshape(len(aligned), self.num_points, 2)

        self.cluster_labels = self._cluster_shapes(aligned)

        X, y = self._calculate_pca_features(aligned, self.cluster_labels, labels)
        self.pca_features = X
        self.labels = y
        return X, y

    def train(self, train_indices=None, test_indices=None):
        if self.pca_features is None or self.labels is None:
            raise RuntimeError("Call preprocess_and_extract_features first.")

        if train_indices is not None:
            X_train = self.pca_features[train_indices]
            y_train = self.labels[train_indices]
        else:
            X_train, y_train = self.pca_features, self.labels

        X_res, y_res = self.smote.fit_resample(X_train, y_train)

        self.model.fit(X_res, y_res)

        y_pred = self.model.predict(X_train)
        print("[MethodBShapePCA] Training Report:")
        print(classification_report(y_train, y_pred))

        if test_indices is not None:
            X_test = self.pca_features[test_indices]
            y_test = self.labels[test_indices]
            y_pred_t = self.model.predict(X_test)
            print("[MethodBShapePCA] Test Report:")
            print(classification_report(y_test, y_pred_t))

    def predict_by_indices(self, indices):
        if self.pca_features is None:
            raise RuntimeError("Call preprocess_and_extract_features first.")
        X = self.pca_features[indices]
        return self.model.predict_proba(X)

    def get_features_and_labels(self):
        return self.pca_features, self.labels

    def plot_clustered_shapes(self, save_path):
        import matplotlib.pyplot as plt
        if self.aligned_shapes is None or self.cluster_labels is None:
            raise RuntimeError("Call preprocess_and_extract_features first.")
        n_cl = len(np.unique(self.cluster_labels))
        cmap = plt.cm.get_cmap('tab20', n_cl)
        plt.figure(figsize=(8,8))
        for c in range(1, n_cl+1):
            idx = np.where(self.cluster_labels==c)[0]
            shapes = self.aligned_shapes[idx]
            for s in shapes:
                plt.scatter(s[:,0], s[:,1], s=4, c=[cmap(c-1)], alpha=0.1)
            cent = shapes.mean(axis=0)
            plt.plot(cent[:,0], cent[:,1], c=cmap(c-1), lw=2)
        plt.axis('equal')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


def main():


    dataset_path = r"D:\1.dataset\16.BenignMagDiagnosis"
    
    print("=== Starting MethodBShapePCA first three steps ===")
    print(f"Dataset path: {dataset_path}")
    

    method = MethodBShapePCA(dataset_path=dataset_path)
    
    print("\nStep 1: Shape contour extraction (_load_all_shapes)")
    try:
        shapes, labels = method._load_all_shapes()
        print(f"Successfully loaded {len(shapes)} shape contours")
        print(f"Number of benign samples: {np.sum(labels == 0)}")
        print(f"Number of malignant samples: {np.sum(labels == 1)}")
        print(f"Points per contour: {shapes[0].shape if len(shapes) > 0 else 'N/A'}")
    except Exception as e:
        print(f"Shape contour extraction failed: {e}")
        return
    
    print("\nStep 2: Shape alignment and standardization (Procrustes + PCA)")
    try:
        ref = shapes[0]
        aligned_shapes = []
        for i, shape in enumerate(shapes):
            aligned = method._proto_procrustes(ref, shape)
            aligned_shapes.append(aligned)
            if i < 5:  # 只显示前5个的信息
                print(f"  样本 {i+1}: 对齐后形状维度 {aligned.shape}")
        
        aligned_shapes = np.array(aligned_shapes)
        print(f"Shape alignment completed, aligned shape array dimensions: {aligned_shapes.shape}")
        print(f"Reference shape selection: first shape (index 0)")
        
        method.aligned_shapes = aligned_shapes.reshape(len(aligned_shapes), method.num_points, 2)
        
    except Exception as e:
        print(f"Shape alignment failed: {e}")
        return
    
    print("\nStep 3: Shape clustering analysis (hierarchical clustering)")
    try:
        cluster_labels = method._cluster_shapes(aligned_shapes)
        method.cluster_labels = cluster_labels
        
        unique_clusters = np.unique(cluster_labels)
        print(f"Clustering completed, cluster labels array length: {len(cluster_labels)}")
        print(f"Number of clusters: {len(np.unique(cluster_labels))}")
        print(f"Sample count per cluster: {np.bincount(cluster_labels)}")
        
        for cluster_id in unique_clusters:
            cluster_count = np.sum(cluster_labels == cluster_id)
            cluster_benign = np.sum((cluster_labels == cluster_id) & (labels == 0))
            cluster_malignant = np.sum((cluster_labels == cluster_id) & (labels == 1))
            print(f"  Cluster {cluster_id}: {cluster_count} samples (benign: {cluster_benign}, malignant: {cluster_malignant})")
            
    except Exception as e:
        print(f"Shape clustering failed: {e}")
        return
    
    print("\n=== First three steps completed ===")
    print("\nResults summary:")
    print(f"- Total samples: {len(shapes)}")
    print(f"- Contour points: {method.num_points}")
    print(f"- Number of clusters: {len(unique_clusters)}")
    print(f"- Aligned shape dimensions: {method.aligned_shapes.shape}")


if __name__ == "__main__":
    main()