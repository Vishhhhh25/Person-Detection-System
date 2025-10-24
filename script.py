import streamlit as st
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import tempfile
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict

class PeopleTracker:
    def __init__(self, frame_height):
        self.tracks = {}
        self.next_id = 0
        self.crossed_people = set()
        self.entry_times = {}
        self.exit_times = {}
        self.max_distance = 50
        self.frame_height = frame_height
        # Minimum height threshold (30% of frame height)
        self.min_height = frame_height * 0.15
        # Maximum height threshold to filter out very tall objects
        self.max_height = frame_height * 0.8
        
    def is_valid_person(self, bbox):
        """Filter out detections that don't look like people"""
        x1, y1, x2, y2 = bbox[:4]
        width = x2 - x1
        height = y2 - y1
        
        # Filter by height
        if height < self.min_height or height > self.max_height:
            return False
        
        # Aspect ratio check (people are typically taller than wide)
        aspect_ratio = height / (width + 1e-5)
        if aspect_ratio < 1.2 or aspect_ratio > 5.0:  # Reasonable range for standing people
            return False
        
        # Filter out detections at very top of frame (likely signs/objects)
        if y1 < self.frame_height * 0.1:
            return False
            
        return True
        
    def update(self, detections, frame_time):
        # Filter valid detections
        valid_detections = [det for det in detections if self.is_valid_person(det)]
        
        current_centers = []
        for det in valid_detections:
            x1, y1, x2, y2 = det[:4]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            current_centers.append((center, det))
        
        # Match detections to existing tracks
        matched_tracks = set()
        new_detections = []
        
        for center, det in current_centers:
            matched = False
            min_dist = float('inf')
            matched_id = None
            
            for track_id, track_data in self.tracks.items():
                if track_id in matched_tracks:
                    continue
                last_pos = track_data['positions'][-1]
                dist = np.sqrt((center[0] - last_pos[0])**2 + (center[1] - last_pos[1])**2)
                
                if dist < self.max_distance and dist < min_dist:
                    min_dist = dist
                    matched_id = track_id
                    matched = True
            
            if matched and matched_id is not None:
                self.tracks[matched_id]['positions'].append(center)
                self.tracks[matched_id]['last_seen'] = frame_time
                self.tracks[matched_id]['bbox'] = det[:4]
                matched_tracks.add(matched_id)
            else:
                new_detections.append((center, det))
        
        # Create new tracks
        for center, det in new_detections:
            self.tracks[self.next_id] = {
                'positions': [center],
                'first_seen': frame_time,
                'last_seen': frame_time,
                'bbox': det[:4]
            }
            self.entry_times[self.next_id] = frame_time
            self.next_id += 1
        
        # Remove old tracks
        to_remove = []
        for track_id, track_data in self.tracks.items():
            if frame_time - track_data['last_seen'] > 2.0:
                to_remove.append(track_id)
                if track_id not in self.crossed_people:
                    self.crossed_people.add(track_id)
                    self.exit_times[track_id] = track_data['last_seen']
        
        for track_id in to_remove:
            del self.tracks[track_id]
        
        return self.tracks

def process_video(video_path, progress_bar, status_text):
    # Load YOLOv8n model
    status_text.text("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Error opening video file")
        return None, None
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output video
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize tracker with frame height
    tracker = PeopleTracker(height)
    
    # Logs data
    logs = []
    frame_count = 0
    
    status_text.text("Processing video...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        frame_time = frame_count / fps
        
        # Create a clean copy for drawing (no trails)
        output_frame = frame.copy()
        
        # Run YOLOv8 detection with higher confidence threshold
        results = model(frame, classes=[0], conf=0.6, verbose=False)  # Increased confidence threshold
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                if conf > 0.6:  # Higher confidence threshold
                    detections.append([x1, y1, x2, y2, conf])
        
        # Update tracker
        tracks = tracker.update(detections, frame_time)
        
        # Draw detections and tracks on clean frame
        for track_id, track_data in tracks.items():
            bbox = track_data['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw ID with background for better visibility
            label = f'ID: {track_id}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(output_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(output_frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Add info overlay with background
        info_text = f'Frame: {frame_count}/{total_frames} | People: {len(tracks)} | Total Crossed: {len(tracker.crossed_people)}'
        text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(output_frame, (5, 5), (text_size[0] + 15, 40), (0, 0, 0), -1)
        cv2.putText(output_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(output_frame)
        
        # Update progress
        progress = frame_count / total_frames
        progress_bar.progress(progress)
        
        # Log data every second
        if frame_count % fps == 0:
            logs.append({
                'timestamp': frame_time,
                'people_in_frame': len(tracks),
                'total_crossed': len(tracker.crossed_people)
            })
    
    cap.release()
    out.release()
    
    # Calculate time in frame for each person
    time_in_frame = []
    for person_id in tracker.crossed_people:
        if person_id in tracker.entry_times and person_id in tracker.exit_times:
            duration = tracker.exit_times[person_id] - tracker.entry_times[person_id]
            time_in_frame.append(duration)
    
    avg_time = np.mean(time_in_frame) if time_in_frame else 0
    
    # Create summary DataFrame
    summary_df = pd.DataFrame({
        'Metric': ['Total People Crossed', 'Average Time in Frame (seconds)', 'Max People at Once'],
        'Value': [
            len(tracker.crossed_people),
            f'{avg_time:.2f}',
            max([log['people_in_frame'] for log in logs]) if logs else 0
        ]
    })
    
    # Create detailed logs DataFrame
    logs_df = pd.DataFrame(logs)
    
    # Create time distribution DataFrame
    time_dist_df = pd.DataFrame({
        'Person ID': list(range(len(time_in_frame))),
        'Time in Frame (seconds)': time_in_frame
    })
    
    status_text.text("Processing complete!")
    
    return output_path, (summary_df, logs_df, time_dist_df)

def create_visualizations(summary_df, logs_df, time_dist_df):
    charts = []
    
    # Chart 1: People over time
    if not logs_df.empty:
        fig1 = px.line(logs_df, x='timestamp', y='people_in_frame',
                      title='People Detected Over Time',
                      labels={'timestamp': 'Time (seconds)', 'people_in_frame': 'Number of People'})
        fig1.update_traces(line_color='#00D9FF')
        charts.append(('People Over Time', fig1))
        
        # Chart 2: Cumulative crossings
        fig2 = px.line(logs_df, x='timestamp', y='total_crossed',
                      title='Cumulative People Crossed',
                      labels={'timestamp': 'Time (seconds)', 'total_crossed': 'Total Crossed'})
        fig2.update_traces(line_color='#00FF88')
        charts.append(('Cumulative Crossings', fig2))
    
    # Chart 3: Time distribution
    if not time_dist_df.empty:
        fig3 = px.histogram(time_dist_df, x='Time in Frame (seconds)',
                           title='Distribution of Time in Frame',
                           nbins=20)
        fig3.update_traces(marker_color='#FF6B6B')
        charts.append(('Time Distribution', fig3))
        
        # Chart 4: Box plot of time
        fig4 = px.box(time_dist_df, y='Time in Frame (seconds)',
                     title='Time in Frame Statistics')
        fig4.update_traces(marker_color='#FFD93D')
        charts.append(('Time Statistics', fig4))
    
    return charts

def main():
    st.set_page_config(page_title="People Detection & Analytics", layout="wide")
    
    st.title("🚶 People Detection and Analytics System")
    st.markdown("### YOLOv8n-based Street Crossing Analysis")
    
    # Sidebar
    with st.sidebar:
        st.header("📤 Upload Video")
        uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'])
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        This system:
        - Detects people using YOLOv8n
        - Filters out false positives (signs, objects)
        - Tracks individuals across frames
        - Counts street crossings
        - Analyzes time in frame
        - Generates detailed analytics
        """)
        
        st.markdown("### Improvements")
        st.success("""
        ✅ Higher confidence threshold
        ✅ Aspect ratio filtering
        ✅ Height-based filtering
        ✅ Position filtering
        ✅ Clean frame rendering (no trails)
        """)
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        
        st.success("✅ Video uploaded successfully!")
        
        # Process button
        if st.button("🎬 Start Processing", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Process video
            output_video, data = process_video(video_path, progress_bar, status_text)
            
            if output_video and data:
                summary_df, logs_df, time_dist_df = data
                
                # Store in session state
                st.session_state.output_video = output_video
                st.session_state.summary_df = summary_df
                st.session_state.logs_df = logs_df
                st.session_state.time_dist_df = time_dist_df
                st.session_state.processed = True
        
        # Display results if processed
        if 'processed' in st.session_state and st.session_state.processed:
            st.markdown("---")
            st.header("📊 Results")
            
            # Tabs for organized display
            tab1, tab2, tab3, tab4 = st.tabs(["📹 Output Video", "📈 Summary", "📋 Detailed Logs", "📊 Analytics"])
            
            with tab1:
                st.subheader("Processed Video with Detections")
                if os.path.exists(st.session_state.output_video):
                    video_file = open(st.session_state.output_video, 'rb')
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download Annotated Video",
                        data=video_bytes,
                        file_name=f"annotated_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                        mime="video/mp4"
                    )
            
            with tab2:
                st.subheader("Summary Statistics")
                st.dataframe(st.session_state.summary_df, use_container_width=True)
                
                # Metrics display
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total People Crossed", 
                             st.session_state.summary_df.iloc[0]['Value'])
                with col2:
                    st.metric("Avg Time in Frame", 
                             f"{st.session_state.summary_df.iloc[1]['Value']}s")
                with col3:
                    st.metric("Max People at Once", 
                             st.session_state.summary_df.iloc[2]['Value'])
            
            with tab3:
                st.subheader("Detailed Logs")
                st.dataframe(st.session_state.logs_df, use_container_width=True)
                
                # Download CSV
                csv = st.session_state.logs_df.to_csv(index=False)
                st.download_button(
                    label="⬇️ Download Logs CSV",
                    data=csv,
                    file_name=f"people_detection_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            
            with tab4:
                st.subheader("Visual Analytics")
                charts = create_visualizations(
                    st.session_state.summary_df,
                    st.session_state.logs_df,
                    st.session_state.time_dist_df
                )
                
                for chart_name, fig in charts:
                    st.plotly_chart(fig, use_container_width=True)
    
    else:
        # Welcome message
        st.info("👈 Please upload a video file to begin processing")
        
        # Display sample features
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 🎯 Detection")
            st.write("YOLOv8n-powered person detection")
        with col2:
            st.markdown("### 📊 Tracking")
            st.write("Multi-object tracking across frames")
        with col3:
            st.markdown("### 📈 Analytics")
            st.write("Comprehensive data analysis")

if __name__ == "__main__":
    main()