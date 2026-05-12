# robot_server
로봇쪽 서버 관련 파일

## 실행 코드

--

### 리더 로봇

```bash
python3 robot_status_uploader.py \
  --robot leader \
  --server http://192.168.0.83:8080
```

### 팔로워 로봇

```bash
python3 robot_status_uploader.py \
  --robot follower \
  --server http://192.168.0.83:8080
```
