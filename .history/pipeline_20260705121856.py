
    print("   Drag and drop that video file directly into the 'data' folder in your VS Code sidebar!")
else:
    # If a video is found, read its properties
    video_path = os.path.join(video_folder, video_files[0])
    print(f"\n✅ Found video file: {video_path}")
    
    # Open the video using OpenCV
    cap = cv2.VideoCapture(video_path)
    
    # Extract structural information from the video
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    
    print("\n📊 Video Properties Analyzed Successfully:")
    print(f"   • Resolution: {int(width)} x {int(height)} pixels")
    print(f"   • Frame Rate: {fps} frames per second")
    print(f"   • Total Frames in Rally: {int(total_frames)}")
    
    # Always clean up and close the video file when done
    cap.release()