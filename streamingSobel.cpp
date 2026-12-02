            /**************************************************************************
* File: streamingSobel.cpp
* 
* Description: Combines grayscale and sobel operations into one function 
               using only 3 row-buffers, which helps reduce the memory
               passes
* 
* Author: Kevin Grant
*
* Revision history
* 
**************************************************************************/

#include "sobel_filter.h"

void initWorkspace(Workspace& workspace, int rows, int columns, int numThreads) {
    // initializing to zeroes is important so that row/col 0 and last row/col are deterministic
    workspace.out = cv::Mat::zeros(rows, columns, CV_8UC1);     

    // scale according to thread count
    workspace.threadBuffers.resize(numThreads);

    // resize each vector length
    for (auto& b: workspace.threadBuffers) {
        b.prev.resize(columns);
        b.curr.resize(columns); 
        b.next.resize(columns); 
        b.vs.resize(columns);
        b.vd.resize(columns);
    }
}

/**************************************************************************
* Function: performStreamingSobel
* 
* Description: combines grayscale + sobel operations into one function using only 3 row-buffers
*              reduces the memory passes
*
* param grayImage: cv::Mat&: The current (color) frame being processed
*                  cv::Mat &SobelImage: the image being written to by all threads
*                  RowBuffers& bufs: prev, curr, and next buffers for each row
*                  int startRow: the row number for the given thread to start
*                  int endRow: the row number for the given thread to end
*
* return: void
*
**************************************************************************/
void performStreamingSobel(const cv::Mat &frame, cv::Mat &out, RowBuffers& bufs, int startRow, int endRow) {
    const int rows = frame.rows;
    const int cols = frame.cols; 
        
    // define first row, guarantees we never start before 1
    int first = std::max(startRow, 1);

    // define end row, guarantees we stop before row - 1
    int last = std::min(endRow, rows - 1); 
  
    // sanity check
    if (first >= last || cols < 3) {
       return;  
    }

    // assign the 3 row buffers without realloation each func call
    uchar *prev = bufs.prev.data(); 
    uchar *curr = bufs.curr.data(); 
    uchar *next = bufs.next.data();

    const cv::Vec3b* srcRow0 = frame.ptr<cv::Vec3b>(first - 1); 
    const cv::Vec3b* srcRow1 = frame.ptr<cv::Vec3b>(first); 
    // priming loop
    for (int x = 0; x < cols; x++) {
        // converts first two rows to grayscale
        prev[x] = (54*srcRow0[x][2] + 183*srcRow0[x][1] + 19*srcRow0[x][0]) >> 8; 
        curr[x] = (54*srcRow1[x][2] + 183*srcRow1[x][1] + 19*srcRow1[x][0]) >> 8;
    }
    
    // main loop 
    for (int y = first; y < last; y++) {
        
        // convert color row y into the free buffer
        const cv::Vec3b* src = frame.ptr<cv::Vec3b>(y + 1); 
        for (int x = 0; x < cols; x++) {
            next[x] = (54*src[x][2] + 183*src[x][1] + 19*src[x][0]) >> 8; 
        }

        //prev=y-2, curr=y-1, next=y
        uchar* dst = out.ptr<uchar>(y);  
        for (int x = 1; x < cols - 1; x++) {
            // sobel operation per usual
            int p00 = prev[x-1]; 
            int p01 = prev[x]; 
            int p02 = prev[x+1]; 

            int p10 = curr[x-1]; 
            int p11 = curr[x]; 
            int p12 = curr[x+1]; 

            int p20 = next[x-1];
            int p21 = next[x]; 
            int p22 = next[x+1]; 
 
            int Gx = (-1 * p00) + (1 * p02) + (-2 * p10) + (2 * p12) + (-1 * p20) + (1 * p22);
            int Gy = (1 * p00) + ( 2 * p01) + (1 * p02) + (-1 * p20) + (-2 * p21) + (-1 * p22);

            int G = std::abs(Gx) + std::abs(Gy); 
            if (G > 255)
                G = 255; 
            
            dst[x] = G; 
        }
        
        // rotate oldest buffer 
        uchar* tmp = prev;
        prev = curr; 
        curr = next; 
        next = tmp; 
    }
}

/**************************************************************************
* Function: performSeparableSobel
*
* Description: same as performStreamingSobel, but Sobel is computed as a
*              separable filter: a VERTICAL pass sums each column of the
*              3-row window once, then a HORIZONTAL pass combines three
*              neighbouring columns. Bit-identical output.
**************************************************************************/
void performSeparableSobel(const cv::Mat& frame, cv::Mat& out, RowBuffers& bufs, int startRow, int endRow) {
    const int rows = frame.rows;
    const int cols = frame.cols; 
        
    // define first row, guarantees we never start before 1
    int first = std::max(startRow, 1);

    // define end row, guarantees we stop before row - 1
    int last = std::min(endRow, rows - 1); 
  
    // sanity check
    if (first >= last || cols < 3) {
       return;  
    }
    
    uchar* prev = bufs.prev.data(); 
    uchar* curr = bufs.curr.data(); 
    uchar* next = bufs.next.data(); 
    int16_t* vs = bufs.vs.data(); 
    int16_t* vd = bufs.vd.data(); 

    // priming gray rows first-1 and first
    const cv::Vec3b* srcRow0 = frame.ptr<cv::Vec3b>(first - 1); 
    const cv::Vec3b* srcRow1 = frame.ptr<cv::Vec3b>(first); 
    for (int x = 0; x < cols; x++) {
        prev[x] = (54*srcRow0[x][2] + 183*srcRow0[x][1] + 19*srcRow0[x][0]) >> 8;
        curr[x] = (54*srcRow1[x][2] + 183*srcRow1[x][1] + 19*srcRow1[x][0]) >> 8;
    }

    for (int y = first; y < last; y++) {
        // grayscale row y+1 into the free buffer
        const cv::Vec3b* src = frame.ptr<cv::Vec3b>(y + 1); 
        for (int x = 0; x < cols; x++) {
            next[x] = (54*src[x][2] + 183*src[x][1] + 19*src[x][0]) >> 8;
        }
    

        // vertical pass: combine the 3 rows once per column
        for (int x = 0; x < cols; x++) {
            // vertical smooth --> Gx
            vs[x] = (int16_t)(prev[x] + 2 * curr[x] + next[x]); 

            //verticial difference --> Gy
            vd[x] = (int16_t)(prev[x] - next[x]);
        }

        // horizontal pass: combine 3 neighboring columns
        uchar* dst = out.ptr<uchar>(y); 
        for (int x = 1; x < cols -1; x++) {
            int Gx = vs[x + 1] - vs[x - 1];
            int Gy = vd[x - 1] + 2 * vd[x] + vd[x + 1];

            int G = std::abs(Gx) + std::abs(Gy); 

            // ensure maximum
            if (G > 255) {
                G = 255; 
            }

            dst[x] = G;
        }
    }

    // rotate buffers 
    uchar* tmp = prev; 
    prev = curr; 
    curr = next; 
    next = tmp; 
    
}

/**************************************************************************
* Function: assignWorkersForSobel
* 
* Description: creates numThreads worker threads for parallelization; destorys
               and joins thread per pixel --> overhead
*
* param grayImage: cv::Mat &frame: current frame being processed
*                  int numThreads: number of threads to create
*                  int64 &grayTicks: accumulated time for grayscale across all threads
*                  int64 &sobelTicks: accumulated time for sobel across all threads

* return: void
*
**************************************************************************/

void assignWorkersForSobel(const cv::Mat &frame, Workspace& workspace, int numThreads, KernelFn kernel) {
    const int workRows = frame.rows - 2; 

    // prepare the threads
    std::vector<std::thread> workers; 
    workers.reserve(numThreads); 

    // launch the threads
    for (int i = 0; i < numThreads; i++) {
        // calculate startRow and endRow for each thread, divide work equally
        int startRow = 1 + i * workRows / numThreads; 
        int endRow = 1 + (i + 1) * workRows / numThreads;

        workers.emplace_back(
            kernel,
            std::cref(frame),                       // passes input frame by constant reference 
            std::ref(workspace.out),                // passes shared output image by reference so all threads can write to it
            std::ref(workspace.threadBuffers[i]),   // passes the thread buffers
            startRow,
            endRow
        ); 
    }

    // waits for all threads to finish
    for (auto& worker : workers) {
        worker.join(); 
    }
}

/**************************************************************************
* Function: workerMain
*
* Description: body of each persistent worker. Waits at the START gate,
*              processes its band, waits at the DONE gate, repeats until
*              the main thread sets quit
*
* param arg: void *: holds the thread pool and thread id
* 
**************************************************************************/
static void* workerMain(void* arg) {
    // define workerArgs for specific thread
    WorkerArgs* a = static_cast<WorkerArgs*>(arg);

    // create thread pool for entire program and pass in current args
    Pool* pool = a->pool; 

    // same plit as before for getting worker rows
    const int workRows = pool->workspace->out.rows - 2; 

    // divide work equally among threads
    const int startRow = 1 + a->id * workRows / pool->numThreads;
    const int endRow = 1 + (a->id + 1) * workRows / pool->numThreads;

    while (1) {
        // sleep until main says to go
        pthread_barrier_wait(&pool->start); 

        // main thread is shutting the pool down
        if (pool->quit) {
            break; 
        }

        // kernel 
        pool->kernel(
            *pool->frame,
            pool->workspace->out,
            pool->workspace->threadBuffers[a->id],
            startRow,
            endRow
        );

        pthread_barrier_wait(&pool->done);
    }

    return nullptr;
}

/**************************************************************************
* Function: startPool
*
* Description: creates the persistent workers ONCE. They immediately go
*              to sleep at the START gate until runPool() opens it.
*
* param pool: Pool&: the thread pool maintains the two barriers, frame pointer,
                     workspace, and the quit flag
* param workspace: Workspace&: holds the output image and the 3 row buffers
* param numThreads: int: number of threads to be created
*
**************************************************************************/
void startPool(Pool& pool, Workspace& workspace, int numThreads, KernelFn kernel) {
    // initialize starting values
    pool.numThreads = numThreads; 
    pool.workspace = &workspace; 
    pool.frame = nullptr; 
    pool.quit = false; 
    pool.kernel = kernel;

    // each gate opens when numThreads workers + 1 have arrived
    pthread_barrier_init(&pool.start, nullptr, numThreads + 1);
    pthread_barrier_init(&pool.done,  nullptr, numThreads + 1);

    pool.threads.resize(numThreads);
    pool.args.resize(numThreads); 

    for (int i = 0; i < numThreads; i++) {
        pool.args[i].pool = &pool;
        pool.args[i].id = i;

        // create thread
        if (pthread_create(&pool.threads[i], nullptr, workerMain, &pool.args[i]) != 0 ) {
            std::fprintf(stderr, "pthread_create failed for worker %d\n", i);
            std::exit(1);
        }
    }
}

/**************************************************************************
* Function: runPool
*
* Description: processes one frame with the already-running workers:
*              open the START gate, then wait at the DONE gate
*
* param pool: Pool&: the thread pool maintains the two barriers, frame pointer,
                     workspace, and the quit flag
* param frame: const cv::Mat&: current frame being processed
*
**************************************************************************/
void runPool(Pool& pool, const cv::Mat& frame) {
    // tell worker which frame
    pool.frame = &frame;
    
    // go; all workers wake up together
    pthread_barrier_wait(&pool.start); 
    
    // all workers sleep until every band is finished
    pthread_barrier_wait(&pool.done);
}

/**************************************************************************
* Function: stopPool
*
* Description: tells the workers to exit and joins them only once
* 
* param pool: Pool&: the thread pool maintains the two barriers, frame pointer,
                     workspace, and the quit flag
* 
**************************************************************************/
void stopPool(Pool& pool) {
    pool.quit = true;                     // 1. set the flag...
    pthread_barrier_wait(&pool.start);    // 2. ...then open the START gate once more
    for (int i = 0; i < pool.numThreads; i++) {
        pthread_join(pool.threads[i], nullptr);   // 3. wait for each to exit
    }
    pthread_barrier_destroy(&pool.start);
    pthread_barrier_destroy(&pool.done);
}

/**************************************************************************
* Function: loadFrame
* 
* Description: loads one BGR frame, either from .ppm file or by decoding
               the first frame of a video file
* 
* param file_path: const std::string&: video file_path to be decoded
* param frame:     cv::Mat& the frame to be analyzed
* 
* return: bool
*
**************************************************************************/
bool loadFrame(const std::string& file_path, cv::Mat& frame) {
    // checks if the last 4 chars of file_path ends with .ppm 
    if (file_path.size() >= 4 && file_path.compare(file_path.size() - 4, 4, ".ppm") == 0) {
        frame = cv::imread(file_path, cv::IMREAD_COLOR);
        return !frame.empty();  
    }

    // else does the normal video decoding 
    else {
        cv::VideoCapture video(file_path);
        return video.isOpened() && video.read(frame);
    }
}


/**************************************************************************
* Function: checksum
* 
* Description: FNV-1a checksum function provided by Professor
*
* return: uint64_t
*
**************************************************************************/

std::uint64_t checksum(const cv::Mat& image) {
    if (image.type() != CV_8UC1) {
        throw std::invalid_argument("checksum expects a CV_8UC1 image");
    }

    std::uint64_t hash = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;

    for (int y = 0; y < image.rows; ++y) {
        const std::uint8_t* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            hash ^= row[x];
            hash *= prime;
        }
    }

    return hash;
}


/**************************************************************************
* Function: main
* 
* Description: Converts each frame to grayscale, performs the sobel 
               operation on each frame, and then displays the image
*
* return: int
*
**************************************************************************/

int main(int argc, char *argv[]) {
    // default values 
    int numThreads = 1;
    int iterations = 30; 
    std::string input = "frame.ppm"; 
    bool dump = false; 
    std::string saveFrame;
    bool usePool = false; 
    std::string kernelName = "direct";
 
    // handle command line arguments
    for (int i = 1; i < argc; i++) {
        std::string argument = argv[i]; 

        if (argument == "--threads" && (i + 1 < argc)) {
            numThreads = std::stoi(argv[++i]); 
        }

        else if (argument == "--iterations" && (i + 1 < argc)) {
            iterations = std::stoi(argv[++i]);
        }

        else if (argument == "--input" && (i + 1 < argc)) {
            input = argv[++i];
        }
        
        else if (argument == "--dump") {
            dump = true; 
        }

        else if (argument == "--kernel" && (i + 1 < argc)) {
            kernelName = argv[++i];
        }

        else if (argument == "--pool") {
            usePool = true; 
        }

        else if (argument == "--save-frame" && (i + 1 < argc)) {
            saveFrame = argv[++i];
        }


        else {
            std::fprintf(stderr, "Usage: %s --threads N --iterations K [--input f] [--dump] [--pool] [--save-frame f] [--kernel NAME]\n", argv[0]);
            return 1; 
        }
    }

    if (numThreads < 1 || iterations < 1) {
        std::fprintf(stderr, "bad arguments\n");
        return 1; 
    }

    // Setup video outside main loop
    cv::Mat frame; 
    if (!loadFrame(input, frame)) {
        std::fprintf(stderr, "Could not load frame from %s\n", input.c_str()); 
        return 1; 
    }

    // one time write
    if (!saveFrame.empty()) {
        cv::imwrite(saveFrame, frame); 
        std::printf("saved %dx%d frame to %s\n", frame.cols, frame.rows, saveFrame.c_str());
        return 0; 
    }
    

    // ensures the output cv video is fullscreen and not any larger (problem I had initially)
    //cv::namedWindow("Sobel", cv::WINDOW_NORMAL);
    //cv::setWindowProperty("Sobel", cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);

    // call the correct function based on passed in kernel
    KernelFn kernel = nullptr; 
    if (kernelName == "direct") {
        kernel = performStreamingSobel;
    }
    
    else if (kernelName == "separable") {
        kernel = performSeparableSobel;
    }

    else {
        std::fprintf(stderr, "Unknown kernel '%s' (choices: direct)\n", kernelName.c_str()); 
        return 1;
    }

    // initialize workspace outside main loop
    Workspace workspace;
    initWorkspace(workspace, frame.rows, frame.cols, numThreads); 

    // create thread pool
    Pool pool; 
    if (usePool == true) {
        startPool(pool, workspace, numThreads, kernel); 
    }

    // start initial timer
    auto t0 = std::chrono::steady_clock::now(); 
    for (int i = 0; i < iterations; i++) {
        if (usePool == true) {
            runPool(pool, frame);
        } 
        
        else {
            assignWorkersForSobel(frame, workspace, numThreads, kernel);
        }
    }
    auto t1 = std::chrono::steady_clock::now(); 

    if (usePool == true) {
        stopPool(pool);
    }

    // time in ms
    double loopMs = std::chrono::duration<double, std::milli>(t1 - t0).count(); 
    std::printf("config=%s kernel=%s threads=%d iterations=%d checksum=%016llx "   
                "loop_ms=%.1f ms_per_frame=%.3f\n",
                usePool ? "optimized-pool" : "optimized", kernelName.c_str(), numThreads, iterations, (unsigned long long)checksum(workspace.out),
                loopMs, loopMs / iterations); 

    if (dump) {
        cv::imwrite("out_optimized_" + std::to_string(numThreads) + "t.png", workspace.out);
    }

    return 0;
}
