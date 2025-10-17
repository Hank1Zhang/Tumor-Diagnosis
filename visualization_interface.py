import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox
from new_exp_paper import MethodBShapePCA
from scipy.spatial.distance import cdist

# Set matplotlib to use default fonts for better compatibility
plt.rcParams['font.family'] = 'DejaVu Sans'

class VisualizationInterface:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.method = MethodBShapePCA(dataset_path=dataset_path)
        self.current_index = 0
        self.image_paths = []
        self.mask_paths = []
        self.labels = []
        
        # Initialize data
        self._load_image_paths()
        self._initialize_method()
        
        # Create tkinter interface
        self.root = tk.Tk()
        self.root.title("Breast Tumor Shape Analysis Visualization Interface")
        self.root.geometry("1400x900")
        
        # Create interface components
        self._create_widgets()
        self._setup_layout()
        
    def _load_image_paths(self):
        """Load all image and mask paths"""
        for category in ['benign', 'malignant']:
            class_dir = os.path.join(self.dataset_path, category)
            if not os.path.isdir(class_dir):
                continue
                
            for fn in os.listdir(class_dir):
                if fn.endswith('_mask.png'):
                    # Get corresponding original image path
                    base_name = fn.replace('_mask.png', '.png')
                    img_path = os.path.join(class_dir, base_name)
                    mask_path = os.path.join(class_dir, fn)
                    
                    if os.path.exists(img_path):
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)
                        self.labels.append(0 if category == 'benign' else 1)
        
        print(f"Loaded {len(self.image_paths)} image-mask pairs")
    
    def _create_widgets(self):
        """Create interface components"""
        # Create main frame
        self.main_frame = ttk.Frame(self.root)
        
        # Left side sample selection area
        self.left_frame = ttk.Frame(self.main_frame)
        
        # Sample list label and filter
        ttk.Label(self.left_frame, text="Sample List", font=('Arial', 12, 'bold')).pack(pady=5)
        
        # Filter frame
        filter_frame = ttk.Frame(self.left_frame)
        filter_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(filter_frame, text="Filter:").pack(side='left')
        self.filter_var = tk.StringVar(value="All")
        filter_combo = ttk.Combobox(filter_frame, textvariable=self.filter_var, 
                                   values=["All", "Benign", "Malignant"], state="readonly", width=8)
        filter_combo.pack(side='left', padx=5)
        filter_combo.bind('<<ComboboxSelected>>', self._on_filter_change)
        
        # Sample list frame
        list_frame = ttk.Frame(self.left_frame)
        list_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create Treeview for displaying sample list
        columns = ('No.', 'Type', 'Cluster', 'Filename')
        self.sample_tree = ttk.Treeview(list_frame, columns=columns, show='headings', height=20)
        
        # Set column headers and widths
        self.sample_tree.heading('No.', text='No.')
        self.sample_tree.heading('Type', text='Type')
        self.sample_tree.heading('Cluster', text='Cluster')
        self.sample_tree.heading('Filename', text='Filename')
        
        self.sample_tree.column('No.', width=50)
        self.sample_tree.column('Type', width=60)
        self.sample_tree.column('Cluster', width=50)
        self.sample_tree.column('Filename', width=150)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(list_frame, orient='vertical', command=self.sample_tree.yview)
        self.sample_tree.configure(yscrollcommand=scrollbar.set)
        
        self.sample_tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Bind selection event
        self.sample_tree.bind('<<TreeviewSelect>>', self._on_sample_select)
        
        # Add info button
        info_button = ttk.Button(self.left_frame, text="Show Sample Info", command=self.show_sample_info)
        info_button.pack(pady=10)
        
        # Right side image display area
        self.right_frame = ttk.Frame(self.main_frame)
        
        # Create matplotlib figure
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        self.fig.suptitle('Breast Tumor Shape Analysis Visualization', fontsize=14)
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, self.right_frame)
    
    def _setup_layout(self):
        """Setup interface layout"""
        self.main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Left side takes 30% width
        self.left_frame.pack(side='left', fill='y', padx=(0, 10))
        self.left_frame.configure(width=350)
        
        # Right side takes 70% width
        self.right_frame.pack(side='right', fill='both', expand=True)
        
        # Display canvas
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Populate sample list
        self._populate_sample_list()
        
        # Initially display first sample
        if len(self.image_paths) > 0:
            self.current_index = 0
            self._select_sample_in_tree(0)
            self.update_display()
    
    def _populate_sample_list(self):
        """Populate sample list"""
        # Clear existing items
        for item in self.sample_tree.get_children():
            self.sample_tree.delete(item)
        
        # Add samples to list
        for i, (img_path, label) in enumerate(zip(self.image_paths, self.labels)):
            label_text = 'Malignant' if label == 1 else 'Benign'
            cluster = self.method.cluster_labels[i] if hasattr(self.method, 'cluster_labels') else 'N/A'
            filename = os.path.basename(img_path)
            
            # Decide whether to display based on filter conditions
            filter_value = self.filter_var.get()
            if filter_value == "All" or \
               (filter_value == "Benign" and label == 0) or \
               (filter_value == "Malignant" and label == 1):
                
                self.sample_tree.insert('', 'end', values=(i+1, label_text, cluster, filename), tags=(str(i),))
    
    def _on_filter_change(self, event):
        """Callback when filter condition changes"""
        self._populate_sample_list()
    
    def _on_sample_select(self, event):
        """Callback when sample is selected"""
        selection = self.sample_tree.selection()
        if selection:
            item = self.sample_tree.item(selection[0])
            sample_index = int(item['values'][0]) - 1  # Convert to 0-based index
            self.current_index = sample_index
            self.update_display()
    
    def _select_sample_in_tree(self, index):
        """Select specified sample in tree widget"""
        for item in self.sample_tree.get_children():
            values = self.sample_tree.item(item)['values']
            if int(values[0]) - 1 == index:  # Convert to 0-based index for comparison
                self.sample_tree.selection_set(item)
                self.sample_tree.see(item)
                break
    
    def _initialize_method(self):
        """初始化MethodBShapePCA并进行预处理"""
        print("Performing shape analysis...")
        try:
            self.method.preprocess_and_extract_features()
            print(f"Shape analysis completed, total {len(self.method.aligned_shapes)} samples")
            print(f"Number of clusters: {len(np.unique(self.method.cluster_labels))}")
        except Exception as e:
            print(f"Shape analysis failed: {e}")
            raise
    
    def _find_similar_contours(self, current_idx):
        """Find contours most similar to current sample"""
        if not hasattr(self.method, 'cluster_labels') or not hasattr(self.method, 'pca_features'):
            return None, None
        
        current_cluster = self.method.cluster_labels[current_idx]
        current_features = self.method.pca_features[current_idx]
        
        # Find all samples in the same cluster
        same_cluster_indices = np.where(self.method.cluster_labels == current_cluster)[0]
        
        if len(same_cluster_indices) < 3:  # Need at least 3 samples (including current sample)
            return None, None
        
        # Calculate distances to current sample
        distances = []
        for idx in same_cluster_indices:
            if idx != current_idx:
                dist = np.linalg.norm(current_features - self.method.pca_features[idx])
                distances.append((dist, idx))
        
        # Sort by distance, take the closest two
        distances.sort(key=lambda x: x[0])
        
        similar1_idx = distances[0][1] if len(distances) > 0 else None
        similar2_idx = distances[1][1] if len(distances) > 1 else None
        
        return similar1_idx, similar2_idx
    
    def _load_and_overlay_mask(self, img_path, mask_path, alpha=0.3):
        """Load image and overlay tumor region"""
        try:
            # Load original image
            img = cv2.imread(img_path)
            if img is None:
                print(f"Cannot load image: {img_path}")
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"Cannot load mask: {mask_path}")
                return img
            
            # Create red overlay
            overlay = img.copy()
            overlay[mask > 0] = [255, 0, 0]  # Red color
            
            # Blend original image and overlay
            result = cv2.addWeighted(img, 1-alpha, overlay, alpha, 0)
            return result
            
        except Exception as e:
            print(f"Error processing image: {e}")
            return None
    
    def _plot_contour_overlay(self, current_idx, similar_idx1, similar_idx2):
        """Draw contour overlay plot"""
        if self.method.aligned_shapes is None:
            return None
            
        current_cluster = self.method.cluster_labels[current_idx]
        cluster_indices = np.where(self.method.cluster_labels == current_cluster)[0]
        
        # Create blank image
        img_size = 256
        overlay_img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
        
        # Draw all contours in cluster (gray)
        for idx in cluster_indices:
            if idx != current_idx:
                contour = self.method.aligned_shapes[idx]
                # Convert contour coordinates to image coordinates
                contour_scaled = ((contour + 1) * img_size / 2).astype(np.int32)
                cv2.polylines(overlay_img, [contour_scaled], True, (128, 128, 128), 1)
        
        # Draw mean contour (blue dashed line)
        cluster_shapes = self.method.aligned_shapes[cluster_indices]
        mean_contour = np.mean(cluster_shapes, axis=0)
        mean_contour_scaled = ((mean_contour + 1) * img_size / 2).astype(np.int32)
        
        # Draw dashed line effect
        for i in range(0, len(mean_contour_scaled), 3):
            if i + 1 < len(mean_contour_scaled):
                cv2.line(overlay_img, tuple(mean_contour_scaled[i]), 
                        tuple(mean_contour_scaled[i+1]), (0, 0, 255), 2)
        
        # Draw similar contours (green and cyan)
        if similar_idx1 is not None:
            contour1 = self.method.aligned_shapes[similar_idx1]
            contour1_scaled = ((contour1 + 1) * img_size / 2).astype(np.int32)
            cv2.polylines(overlay_img, [contour1_scaled], True, (0, 255, 0), 2)
        
        if similar_idx2 is not None:
            contour2 = self.method.aligned_shapes[similar_idx2]
            contour2_scaled = ((contour2 + 1) * img_size / 2).astype(np.int32)
            cv2.polylines(overlay_img, [contour2_scaled], True, (0, 255, 255), 2)
        
        # Draw current contour (red bold)
        current_contour = self.method.aligned_shapes[current_idx]
        current_contour_scaled = ((current_contour + 1) * img_size / 2).astype(np.int32)
        cv2.polylines(overlay_img, [current_contour_scaled], True, (255, 0, 0), 3)
        
        return overlay_img
    
    def create_visualization(self):
        """创建并显示可视化界面"""
        # 启动tkinter主循环
        self.root.mainloop()
    
    def update_display(self):
        """Update display content"""
        if self.current_index >= len(self.image_paths):
            return
            
        # Clear all subplots
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()
        self.ax4.clear()
        
        # Get current sample information
        img_path = self.image_paths[self.current_index]
        mask_path = self.mask_paths[self.current_index]
        label = self.labels[self.current_index]
        label_text = 'Malignant' if label == 1 else 'Benign'
        
        # Find similar contours
        similar_idx1, similar_idx2 = self._find_similar_contours(self.current_index)
        
        # Plot 1: Original image + tumor marking
        img_with_mask = self._load_and_overlay_mask(img_path, mask_path)
        if img_with_mask is not None:
            self.ax1.imshow(img_with_mask)
            self.ax1.set_title(f'Original Image ({label_text})')
            self.ax1.axis('off')
        
        # Plot 2: Contour overlay
        if self.method.aligned_shapes is not None:
            current_cluster = self.method.cluster_labels[self.current_index]
            cluster_indices = np.where(self.method.cluster_labels == current_cluster)[0]
            
            # Draw all contours in cluster (light gray)
            for idx in cluster_indices:
                if idx != self.current_index and idx != similar_idx1 and idx != similar_idx2:
                    shape = self.method.aligned_shapes[idx]
                    self.ax2.plot(shape[:, 0], shape[:, 1], 'lightgray', alpha=0.3, linewidth=1)
            
            # Calculate and draw mean contour (bold dashed line)
            cluster_shapes = self.method.aligned_shapes[cluster_indices]
            mean_shape = np.mean(cluster_shapes, axis=0)
            self.ax2.plot(mean_shape[:, 0], mean_shape[:, 1], 'black', linestyle='--', linewidth=3, label='Mean Contour')
            
            # Draw current contour (red)
            current_shape = self.method.aligned_shapes[self.current_index]
            self.ax2.plot(current_shape[:, 0], current_shape[:, 1], 'red', linewidth=2, label='Current Contour')
            
            # Draw most similar contours
            if similar_idx1 is not None:
                similar_shape1 = self.method.aligned_shapes[similar_idx1]
                self.ax2.plot(similar_shape1[:, 0], similar_shape1[:, 1], 'blue', linewidth=2, label='Similar Contour 1')
            
            if similar_idx2 is not None:
                similar_shape2 = self.method.aligned_shapes[similar_idx2]
                self.ax2.plot(similar_shape2[:, 0], similar_shape2[:, 1], 'green', linewidth=2, label='Similar Contour 2')
            
            self.ax2.set_aspect('equal')
            self.ax2.legend()
            self.ax2.set_title(f'Contour Overlay - Cluster {current_cluster}')
            self.ax2.grid(True, alpha=0.3)
        
        # Plot 3: Similar contour 1 original image
        if similar_idx1 is not None:
            img_path1 = self.image_paths[similar_idx1]
            mask_path1 = self.mask_paths[similar_idx1]
            label1 = self.labels[similar_idx1]
            label_text1 = 'Malignant' if label1 == 1 else 'Benign'
            
            img_with_mask1 = self._load_and_overlay_mask(img_path1, mask_path1)
            if img_with_mask1 is not None:
                self.ax3.imshow(img_with_mask1)
                self.ax3.set_title(f'Similar Contour 1 ({label_text1})')
                self.ax3.axis('off')
        else:
            self.ax3.text(0.5, 0.5, 'No Similar Contour 1', ha='center', va='center', transform=self.ax3.transAxes)
            self.ax3.set_title('Similar Contour 1')
        
        # Plot 4: Similar contour 2 original image
        if similar_idx2 is not None:
            img_path2 = self.image_paths[similar_idx2]
            mask_path2 = self.mask_paths[similar_idx2]
            label2 = self.labels[similar_idx2]
            label_text2 = 'Malignant' if label2 == 1 else 'Benign'
            
            img_with_mask2 = self._load_and_overlay_mask(img_path2, mask_path2)
            if img_with_mask2 is not None:
                self.ax4.imshow(img_with_mask2)
                self.ax4.set_title(f'Similar Contour 2 ({label_text2})')
                self.ax4.axis('off')
        else:
            self.ax4.text(0.5, 0.5, 'No Similar Contour 2', ha='center', va='center', transform=self.ax4.transAxes)
            self.ax4.set_title('Similar Contour 2')
        
        # Update window title
        self.fig.suptitle(f'Breast Tumor Shape Analysis Visualization - Sample {self.current_index + 1}/{len(self.image_paths)}', fontsize=14)
        
        # Adjust layout and refresh canvas
        plt.tight_layout()
        self.canvas.draw()
    
    def show_sample_info(self):
        """Display detailed information of current sample"""
        if self.current_index >= len(self.image_paths):
            return
            
        label = self.labels[self.current_index]
        label_text = 'Malignant' if label == 1 else 'Benign'
        cluster = self.method.cluster_labels[self.current_index]
        
        similar_idx1, similar_idx2 = self._find_similar_contours(self.current_index)
        
        # Diagnosis results based on current sample label
        diagnosis_result = label_text.lower()
        
        info_text = f"""Sample Information:
Sample Index: {self.current_index + 1}/{len(self.image_paths)}
Diagnosis: {label_text}
Cluster: {cluster}
Image File: {os.path.basename(self.image_paths[self.current_index])}
Similar Sample 1: {similar_idx1 + 1 if similar_idx1 is not None else 'None'}
Similar Sample 2: {similar_idx2 + 1 if similar_idx2 is not None else 'None'}

Diagnosis Results:
TFDR: {diagnosis_result}
MFDR: {diagnosis_result}
BFDR: {diagnosis_result}
SFDR: {diagnosis_result}
Final Result: {diagnosis_result}"""
        
        print(info_text)
        # Display information dialog
        messagebox.showinfo("Sample Information", info_text)


def main():
    """Main function"""
    import sys
    
    # Default dataset path
    default_dataset_path = r'D:\1.dataset\16.BenignMagDiagnosis'
    
    # Check if dataset path is provided as command line argument
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = default_dataset_path
    
    try:
        # Create visualization interface with dataset path
        viz = VisualizationInterface(dataset_path)
        viz.create_visualization()
    except Exception as e:
        print(f"Program error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()